import asyncio
from claude_agent_sdk import query, ClaudeAgentOptions

BASE_DIR = "/home/keyush06/partselect_agent/Aside: ML/Ablation studies & Eval"

async def run_processing_agent(specialty_key: str, dataset_type: str):
    """
    Placeholder for the Processing agent which will run 0_process_opnotes_updates.py
    """
    script_path = f"{BASE_DIR}/0_process_opnotes_updated.py"

    ## running the query for the agent
    async for message in query(
        prompt = f"""
        You are a processing agent that runs the code in one of the standalone python scripts that is stored at {script_path}
        Your job is to patch the extraction script, run it, then restore original values.

        Script: {script_path}

        Step 1 - Patch some variables temporarily in the script:
        Run these two sed commands to update the script parameters:
        sed -i 's/^specialty_key = .*/specialty_key = "{specialty_key}"/' {script_path}
        sed -i 's/^dataset_key = .*/dataset_key = "{dataset_type}"/' {script_path}

        Then read lines 48-52 of the script to confirm the patch worked.

        STEP 2 — RUN the script:
        cd "{BASE_DIR}" && python3 0_process_opnotes_updated.py
        
        This script calls GPT-5.2 on each text file and produces JSON outputs.
        It may take several minutes. Let it finish completely.

        STEP 3 — RESTORE original values (ALWAYS do this, even if Step 2 failed):
        sed -i 's/^specialty_key = .*/specialty_key = "appendectomy" # or "crs"/' {script_path}
        sed -i 's/^dataset_key = .*/dataset_key = "manual_redacted"   # or "auto_redacted"/' {script_path}
        
        Then read lines 48-52 again to confirm restore worked.


        STEP 4 - REPORT the results:
        - Whether the script succeeded or failed
        - How many .json files exist in the output directory
        - The full path of the output directory


        STEP 5 - There should be as many JSON files as the text files in the input directory + 1 extra JSON file that has all the information related to the specific run.
        For example, if there are 10 text files in the input directory, there should be 11 JSON files in the output directory (10 PIDs based JSON files + 1 run.json).

        If the number of JSON files are not equal to (number of text files + 1) then report that as a failure with the reason being the mismatch in expected vs actual JSON file count.
        """,
        options=ClaudeAgentOptions(allowed_tools=["Bash", "Read"])
    ):
        if hasattr(message, 'result'):
            agent_output = message.result

    return agent_output

if __name__ == "__main__":
    async def main():
        output = await run_processing_agent(
            specialty_key="obgyn",
            dataset_type="manual_redacted"
        )
        print(output)
    asyncio.run(main())

