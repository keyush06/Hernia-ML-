import asyncio
from claude_agent_sdk import query, ClaudeAgentOptions

BASE_DIR = "/home/keyush06/partselect_agent/Aside: ML/Ablation studies & Eval"
CONFIG_PATH = f"{BASE_DIR}/config.yaml"

async def run_config_agent(specialty: str, dataset_type: str, gtts_excel: str) -> str:
    """
    Updates config.yaml for the given specialty and dataset_type ('manual_redacted' or 'auto_redacted').
    Returns output string.
    """
    agent_output = ""

    if dataset_type == "manual_redacted":
        experiment_name = f"{specialty}_manualredacted_gpt5_v1"
        input_path = f"{BASE_DIR}/{specialty.upper()}_agent/{specialty.upper()}_agent MRMA/Manually Redacted Op Notes"
        output_path = f"{BASE_DIR}/{specialty.upper()}_agent/{specialty.upper()}_agent MRMA"
        gt_sheet = "MRMA GTTS - SLIM"
    else:
        experiment_name = f"{specialty}_autoredacted_gpt5_v1"
        input_path = f"{BASE_DIR}/{specialty.upper()}_agent/{specialty.upper()}_agent ARMA/ARMA Text Files"
        output_path = f"{BASE_DIR}/{specialty.upper()}_agent/{specialty.upper()}_agent ARMA"
        gt_sheet = "ARMA GTTS - SLIM"

    async for message in query(
        prompt=f"""
        You are a config agent for a surgical NLP pipeline.
        Update the YAML config file at: {CONFIG_PATH}

        Make the following changes:
        1. Set experiment_name to: "{experiment_name}"
        2. Under specialty.{specialty}.datasets.{dataset_type}.gtts, set:
           - input: "{input_path}"
           - output: "{output_path}"
        3. Set ground_truth_file to: "{gtts_excel}"
        4. Set ground_truth_sheet_name to: "{gt_sheet}"
        5. Set auto_redacted_source_file to: "{gtts_excel}"
        6. Set auto_redacted_sheet_name to: "ARMA GTTS - SLIM"

        If the specialty key doesn't exist under specialty:, create it with the correct structure.
        Preserve all other existing config values.

        After saving, confirm what was changed.
        """,
        options=ClaudeAgentOptions(allowed_tools=["Read", "Edit", "Bash"])
    ):
        if hasattr(message, 'result'):
            agent_output = message.result

    return agent_output

if __name__ == "__main__":
    async def main():
        output = await run_config_agent(
            specialty="obgyn",
            dataset_type="manual_redacted",
            gtts_excel="/home/keyush06/partselect_agent/Aside: ML/Ablation studies & Eval/OBGYN/OBGYN NLP GTTS - Manually Redacted (MRMA) AND Autoredacted (ARMA) 2.16.2026 - USE SLIM.xlsx"
        )
        print(output)
    asyncio.run(main())
