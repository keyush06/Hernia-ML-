import asyncio
import json
from claude_agent_sdk import query, ClaudeAgentOptions

async def setup_agent_judge(agent_output: str, expected_file_count: int) -> dict:
    """Validates the setup agent's output. Returns {verdict, reason}."""
    result = {"verdict": "FAIL", "reason": "No response from judge"}

    async for message in query(
        prompt=f"""
        You are a strict validation judge for a surgical NLP pipeline setup step.

        AGENT OUTPUT:
        {agent_output}

        RUBRIC:
        1. At least 4 directories must have been created or already existed.
        2. At least {expected_file_count} .txt files must have been copied.
        3. The output must confirm both MRMA and ARMA directories exist.

        Respond with ONLY this JSON (no extra text):
        {{"verdict": "PASS" or "FAIL", "reason": "one sentence"}}
        """,
        options=ClaudeAgentOptions(allowed_tools=[])
    ):
        if hasattr(message, 'result'):
            try:
                raw = message.result.strip()
                # Strip markdown code fences if present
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
        # Test with a passing output
        verdict = await setup_agent_judge(
            agent_output="10 directories created. 61 .txt files copied. MRMA and ARMA directories confirmed.",
            expected_file_count=60
        )
        print("Test PASS:", verdict)

        # Test with a failing output
        verdict = await setup_agent_judge(
            agent_output="5 directories created. 3 .txt files copied.",
            expected_file_count=60
        )
        print("Test FAIL:", verdict)

    asyncio.run(main())
