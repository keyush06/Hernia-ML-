import asyncio
import json
from claude_agent_sdk import query, ClaudeAgentOptions

async def processing_agent_judge(agent_output: str, expected_json_count: int) -> dict:
    """Validates processing agent output. Returns {verdict, reason}."""
    result = {"verdict": "FAIL", "reason": "No response from judge"}

    async for message in query(
        prompt=f"""
        You are a strict validation judge for the processing step of a surgical NLP pipeline.

        AGENT OUTPUT:
        {agent_output}

        RUBRIC:
        1. The script must have run successfully (no fatal errors).
        2. The number of .json files produced (excluding run.json) must equal {expected_json_count}.
        3. The original script parameters (lines 49-51) must have been restored.
        4. The output directory path must be reported.

        If the json count does not match {expected_json_count}, verdict is FAIL with reason stating 
        the actual vs expected count and which PIDs are missing (if reported).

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
