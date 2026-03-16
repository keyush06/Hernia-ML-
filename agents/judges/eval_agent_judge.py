import asyncio
import json
from claude_agent_sdk import query, ClaudeAgentOptions

async def eval_agent_judge(agent_output: str) -> dict:
    """Validates evaluation agent output. Returns {verdict, reason}."""
    result = {"verdict": "FAIL", "reason": "No response from judge"}

    async for message in query(
        prompt=f"""
        You are a strict validation judge for the evaluation step of a surgical NLP pipeline.

        AGENT OUTPUT:
        {agent_output}

        RUBRIC — ALL of the following must be true for a PASS:
        1. The posthoc_processing.py script must have run successfully (no fatal errors / tracebacks).
        2. An eval_artifacts/ directory must exist in the output directory.
        3. The following files must have been created inside eval_artifacts/:
           a) A processed predictions Excel file (pattern: *_agent_v1.xlsx)
           b) A confusion matrices Excel file (pattern: *_confusion_matrices.xlsx)
           c) A posthoc flat comparison Excel file (pattern: *_flat_comparison.xlsx)
           d) combined_predictions.xlsx (from GTTSEvaluator)
           e) shared_pids_flat_comparison.xlsx (from GTTSEvaluator)
        4. A heatmap plots directory must exist with .png files inside it.

        If any of these are missing, verdict is FAIL with reason stating which artifacts are missing.

        Respond with ONLY this JSON (no extra text):
        {{"verdict": "PASS" or "FAIL", "reason": "one sentence"}}
        """,
        options=ClaudeAgentOptions(allowed_tools=[])
    ):
        if hasattr(message, 'result'):
            try:
                raw = message.result.strip()
                if raw.startswith("```"):
                    raw = raw.split("```")[1]
                    if raw.startswith("json"):
                        raw = raw[4:]
                result = json.loads(raw.strip())
            except Exception:
                result = {"verdict": "FAIL", "reason": message.result}

    return result

if __name__ == "__main__":
    async def main():
        verdict = await eval_agent_judge(
            agent_output="Script succeeded. eval_artifacts/ contains: final_agent_v1.xlsx, final_agent_v1.pkl, final_agent_v1_gpt_5_2_run_confusion_matrices.xlsx, final_agent_v1_gpt_5_2_run_v3_shared_posthoc_flat_comparison.xlsx, combined_predictions.xlsx, shared_pids_flat_comparison.xlsx. Heatmap PNGs saved in final_agent_v1_gpt_5_2_run_confusion_matrices_plots/ with 24 .png files."
        )
        print("Test:", verdict)

    asyncio.run(main())
