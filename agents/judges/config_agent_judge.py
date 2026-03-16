import asyncio
import json
from claude_agent_sdk import query, ClaudeAgentOptions

async def config_agent_judge(agent_output: str, specialty: str, dataset_type: str) -> dict:
    """Validates the config agent's output. Returns {verdict, reason}."""
    result = {"verdict": "FAIL", "reason": "No response from judge"}

    experiment_name = f"{specialty}_manualredacted_gpt5_v1" if dataset_type == "manual_redacted" else f"{specialty}_autoredacted_gpt5_v1"

    async for message in query(
        prompt=f"""
        You are a strict validation judge for a config update step.

        AGENT OUTPUT:
        {agent_output}

        RUBRIC:
        1. experiment_name must be set to "{experiment_name}"
        2. The specialty "{specialty}" must have been updated or created in config.
        3. Both input and output paths must have been set.
        4. ground_truth_file must have been set.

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
