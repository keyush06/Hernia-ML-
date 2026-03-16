import asyncio
from claude_agent_sdk import query, ClaudeAgentOptions

BASE_DIR = "/home/keyush06/partselect_agent/Aside: ML/Ablation studies & Eval"

async def run_eval_agent(specialty_key: str, dataset_type: str):
    """
    Evaluation agent that runs posthoc_processing.py to generate
    confusion matrices, flat comparisons, and processed prediction artifacts.
    """
    script_path = f"{BASE_DIR}/posthoc_processing.py"

    async for message in query(
        prompt=f"""
        You are an evaluation agent for a surgical NLP pipeline.
        Your job is to run the posthoc processing script that generates evaluation artifacts.

        Script: {script_path}

        STEP 1 — Verify last_run.json exists:
        Check that {BASE_DIR}/last_run.json exists and read it.
        It should contain output_dir, dataset_key, subset_key, experiment, and model.
        Print its contents so we can confirm it matches specialty "{specialty_key}" and dataset "{dataset_type}".

        STEP 2 — RUN the script:
        cd "{BASE_DIR}" && python3 posthoc_processing.py

        This script runs GTTSEvaluator, applies posthoc rules, generates confusion matrices,
        and saves evaluation artifacts. It may take a few minutes. Let it finish completely.

        STEP 3 — REPORT the results:
        - Whether the script succeeded or failed (include any error messages if it failed)
        - List all files created in the eval_artifacts/ subdirectory of the output_dir from last_run.json
        - Specifically check for:
          a) A processed predictions Excel file (*_agent_v1.xlsx)
          b) A confusion matrices Excel file (*_confusion_matrices.xlsx)
          c) A flat comparison Excel file (*_flat_comparison.xlsx)
          d) Heatmap PNG plots directory
        """,
        options=ClaudeAgentOptions(allowed_tools=["Bash", "Read"])
    ):
        if hasattr(message, 'result'):
            agent_output = message.result

    return agent_output

if __name__ == "__main__":
    async def main():
        output = await run_eval_agent(
            specialty_key="obgyn",
            dataset_type="manual_redacted"
        )
        print(output)
    asyncio.run(main())
