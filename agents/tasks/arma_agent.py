import asyncio
from claude_agent_sdk import query, ClaudeAgentOptions

BASE_DIR = "/home/keyush06/partselect_agent/Aside: ML/Ablation studies & Eval"
CONFIG_PATH = f"{BASE_DIR}/config.yaml"

async def run_arma_agent(specialty:str, gtts_file_name:str = None, sheet_name:str = None, mapping_file:str=None):
    """
    This function finds the names full_combination_id from the mapping file.
    """
    if not gtts_file_name or not mapping_file:
        print("The gtts file and the autoredacted mapping file is important.")
        return
    
    if not sheet_name:
        sheet_name = "ARMA GTTS - SLIM"
    ## we have the gtts file from the arguments
    async for message in query(
        prompt=f"""

        You are an ARMA matching agent for a surgical NLP pipeline.
        Your job is to find ARMA text files for the "{specialty}" specialty and copy them to the correct directory.

        Steps:
        1. Read the GTTS Excel file: {gtts_file_name}
           - Use sheet name: "{sheet_name}"
           - Extract all (corrected_pid, proc_date) pairs.

        2. Read the mapping file: {mapping_file}
           - Match on (corrected_pid, date_procedure) between the GTTS sheet and this mapping file.
           - For each match, get the full_combination_id (these end with _A, _B, etc.).

        3. For each matched full_combination_id, copy the corresponding .txt file from:
           {BASE_DIR}/Autoredacted_data/AutoRedacted_text_files_v2/
           into:
           {BASE_DIR}/{specialty.upper()}_agent/{specialty.upper()}_agent ARMA/ARMA Text Files/

        4. Report:
           - How many PIDs were matched
           - How many .txt files were copied
           - Any unmatched PIDs (list them with their proc_date)
        """,
        options=ClaudeAgentOptions(allowed_tools=["Bash"])
    ):
        
        if hasattr(message, 'result'):
            print(message.result)
            agent_output = message.result

    return agent_output
    
if __name__ == "__main__":
    async def main():
        output = await run_arma_agent(
            specialty="obgyn",
            gtts_file_name="/home/keyush06/partselect_agent/Aside: ML/Ablation studies & Eval/OBGYN/OBGYN NLP GTTS - Manually Redacted (MRMA) AND Autoredacted (ARMA) 2.16.2026 - USE SLIM.xlsx",
            mapping_file="/home/keyush06/partselect_agent/Aside: ML/Ablation studies & Eval/Autoredacted_data/pid_proc_date_combinations_mapping.xlsx"
        )
        print(output)
    asyncio.run(main())

    


