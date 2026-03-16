import asyncio
from claude_agent_sdk import query, ClaudeAgentOptions

BASE_DIR = "/home/keyush06/partselect_agent/Aside: ML/Ablation studies & Eval"

async def run_setup_agent(specialty: str, mrma_source_dir: str) -> str:
    """Creates the directory structure for a new specialty. Returns output string."""
    agent_output = ""

    async for message in query(
        prompt=f"""
        You are a setup agent for a surgical NLP pipeline.

        For the specialty "{specialty}", create this exact directory structure:

        Root: {BASE_DIR}/{specialty.upper()}_agent/

        Directories to create inside the root:
        - {specialty.upper()}_agent MRMA/Manually Redacted Op Notes/
        - {specialty.upper()}_agent MRMA/gpt-5.2/{specialty}_manualredacted_gpt5_v1/eval_artifacts/
        - {specialty.upper()}_agent ARMA/ARMA Text Files/
        - {specialty.upper()}_agent ARMA/gpt-5.2/{specialty}_autoredacted_gpt5_v1/eval_artifacts/

        Then copy all .txt files from {mrma_source_dir} into:
        {BASE_DIR}/{specialty.upper()}_agent/{specialty.upper()}_agent MRMA/Manually Redacted Op Notes/

        If directories already exist, skip creation and just report that.
        Report how many directories were created and how many .txt files were copied. Also mention the whole path of the parent directory created or used.
        """,
        options=ClaudeAgentOptions(allowed_tools=["Bash"])
    ):
        if hasattr(message, 'result'):
            agent_output = message.result

    return agent_output

if __name__ == "__main__":
    async def main():
        output = await run_setup_agent(
            specialty="obgyn",
            mrma_source_dir="/home/keyush06/partselect_agent/Aside: ML/Ablation studies & Eval/OBGYN/OBGYN MRMA/Manually Redacted Op Notes"
        )
        print(output)
    asyncio.run(main())
