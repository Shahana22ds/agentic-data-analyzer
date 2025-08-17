import sys
import asyncio
import os
import logging
from dataclasses import dataclass, field
from pyexpat import features
import hashlib
import ast

import logfire
import datasets
import duckdb
import httpx
from starlette.datastructures import UploadFile as StarletteUploadFile
from fastapi import FastAPI, Request, HTTPException, status
from pydantic_ai import Agent, ModelRetry, RunContext, CodeExecutionTool
from pydantic_ai.common_tools.duckduckgo import duckduckgo_search_tool
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider
import pandas as pd
import dotenv
from bs4 import BeautifulSoup

dotenv.load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
LOGFIRE_TOKEN = os.getenv("LOGFIRE_TOKEN")

logging.basicConfig(level=logging.INFO)

# configure logfire
logfire.configure(token=LOGFIRE_TOKEN)
logfire.instrument_pydantic_ai()
    
app = FastAPI(
    title = "Data Analyst AI Agent",
    description = "An API endpoint to serve data analyzer AI agent, that answers to questions after data analysis (extract the data by scraping from sources, clean it and prepare it, analyze and format in the requested format and return)",
    version = "Final"
)

async def log_to_file(file_name: str, message: str):
    """Log a message to a file."""
    with open(file_name, "a") as log_file:
        log_file.write(f"{message}\n")

@dataclass
class AnalystAgentDeps:
    output: dict[str, pd.DataFrame] = field(default_factory=dict)
    last_code_hash: str | None = None
    code_cycle_count: int = 0
    round: int = 0

    def store(self, value: pd.DataFrame) -> str:
        """Store the output in deps and return the reference such as dataset1 to be used by the LLM."""
        ref = f'dataset{len(self.output) + 1}'
        self.output[ref] = value
        return ref

    def get(self, ref: str) -> pd.DataFrame:
        if ref not in self.output:
            raise ModelRetry(
                f'Error: {ref} is not a valid variable reference. Check the previous messages and try again.'
            )
        return self.output[ref]


provider = GoogleProvider(api_key=GOOGLE_API_KEY)
model = GoogleModel('gemini-1.5-pro-latest', provider=provider)
analyst_agent = Agent(
    model,
    deps_type=AnalystAgentDeps,
    # builtin_tools=[CodeExecutionTool()],
    tools=[duckduckgo_search_tool()],
    instructions='You are a data analyst and your job is to analyze the data according to the user request. First split the instructions into simple tasks that need to be performed in a sequence to achieve the goal. For each task you may may use the available tools to assist you in your analysis. You may generate python code to do web scraping or analysis etc. and use the tools provided to run the code.'
)



@analyst_agent.tool
def load_dataset(
    ctx: RunContext[AnalystAgentDeps],
    path: str,
    split: str = 'train',
) -> str:
    """Load the `split` of dataset `dataset_name` from huggingface.

    Args:
        ctx: Pydantic AI agent RunContext
        path: name of the dataset in the form of `<user_name>/<dataset_name>`
        split: load the split of the dataset (default: "train")
    """
    # begin load data from hf
    builder = datasets.load_dataset_builder(path)  # pyright: ignore[reportUnknownMemberType]
    splits: dict[str, datasets.SplitInfo] = builder.info.splits or {}  # pyright: ignore[reportUnknownMemberType]
    if split not in splits:
        raise ModelRetry(
            f'{split} is not valid for dataset {path}. Valid splits are {",".join(splits.keys())}'
        )

    builder.download_and_prepare()  # pyright: ignore[reportUnknownMemberType]
    dataset = builder.as_dataset(split=split)
    assert isinstance(dataset, datasets.Dataset)
    dataframe = dataset.to_pandas()
    assert isinstance(dataframe, pd.DataFrame)
    # end load data from hf
    
    features = dataset.info.features
    label_names = features['label'].names

    dataframe['label'] = dataframe['label'].apply(lambda x: label_names[x])

    # store the dataframe in the deps and get a ref like "Out[1]"
    ref = ctx.deps.store(dataframe)
    # construct a summary of the loaded dataset
    output = [
        f'Loaded the dataset as `{ref}`.',
        f'Description: {dataset.info.description}'
        if dataset.info.description
        else None,
        f'Features: {dataset.info.features!r}' if dataset.info.features else None,
    ]
    return '\n'.join(filter(None, output))

@analyst_agent.tool
def run_duckdb(ctx: RunContext[AnalystAgentDeps], dataset: str, sql: str) -> str:
    """Run DuckDB SQL query on the DataFrame.

    Note that the virtual table name used in DuckDB SQL must be `dataset{#}`.

    Args:
        ctx: Pydantic AI agent RunContext
        dataset: reference string to the DataFrame
        sql: the query to be executed using DuckDB
    """
    logging.info(f"Running DuckDB query on {dataset}: {sql}")
    data = ctx.deps.get(dataset)
    logging.info(f"Data preview:\n{data.head().to_string()}")
    result = duckdb.query_df(df=data, virtual_table_name=dataset, sql_query=sql)
    # pass the result as ref (because DuckDB SQL can select many rows, creating another huge dataframe)
    ref = ctx.deps.store(result.df())  # pyright: ignore[reportUnknownMemberType]
    return f'Executed SQL, result is `{ref}`'


@analyst_agent.tool
def display(ctx: RunContext[AnalystAgentDeps], name: str) -> str:
    """Display at most 5 rows of the dataframe."""
    dataset = ctx.deps.get(name)
    return dataset.head().to_string()  # pyright: ignore[reportUnknownMemberType]

CODE_EXECUTION_ROUNDS_LIMIT = 3
FORBIDDEN_CODE_SNIPPETS = [
    "import os",
    "import subprocess",
    "import socket",
    "__import__",
    "subprocess",
]

def is_code_safe(code: str) -> bool:
    # Basic safety filter to prevent dangerous operations in generated code
    for snippet in FORBIDDEN_CODE_SNIPPETS:
        if snippet in code:
            return False
    return True

@analyst_agent.tool
async def run_python_code(ctx: RunContext[AnalystAgentDeps], code: str) -> str:
    """Run Python code generated by LLM using a subprocess and pipes (stdin/stdout/stderr)."""

    # Check if the code is safe before execution
    if not is_code_safe(code):
        return "Error: The code contains forbidden patterns and cannot be executed."

    # Limit the number of execution rounds
    if ctx.deps.round > CODE_EXECUTION_ROUNDS_LIMIT:
        return "Error: Exceeded maximum code execution rounds."

    # Track code execution cycles to prevent infinite loops
    code_hash = hashlib.sha256(code.encode('utf-8')).hexdigest()
    if ctx.deps.last_code_hash == code_hash:
        ctx.deps.code_cycle_count += 1
    else:
        ctx.deps.last_code_hash = code_hash
        ctx.deps.code_cycle_count = 0

    ctx.deps.round += 1

    if ctx.deps.code_cycle_count > 5:
        return "Error: Detected potential infinite loop in code execution."

    # Start a Python subprocess in unbuffered mode
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-u",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    if not code.endswith("\n"):
        code += "\n"

    try:
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(code.encode("utf-8")),
            timeout=30
        )
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return "Error: code execution timed out"

    if proc.returncode != 0:
        err_text = stderr.decode("utf-8", errors="replace")
        return f"Error (exit code {proc.returncode}):\n{err_text}"

    out_text = stdout.decode("utf-8", errors="replace").strip()
    return out_text if out_text else "Execution finished with no output"

@app.post("/api")
async def analyze_data(request: Request):
    form_data = await request.form()

    if "questions.txt" not in form_data or not isinstance(form_data["questions.txt"], StarletteUploadFile):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The 'questions.txt' file is mandatory.")

    question = (await form_data["questions.txt"].read()).decode('utf-8')

    logging.info(f"Received question: {question}")

    deps = AnalystAgentDeps()
    res = await analyst_agent.run(
        user_prompt=question,
        deps=deps
    )

    # Return the raw output string directly, without wrapping in a JSON object
    return res.output


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
