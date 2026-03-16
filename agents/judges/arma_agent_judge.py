import asyncio
import json
from claude_agent_sdk import query, ClaudeAgentOptions

async def arma_agent_judge(agent_output: str, expected_match_count: int) -> dict:
    """Validates the ARMA agent's output. Returns {verdict, reason}."""
    result = {"verdict": "FAIL", "reason": "No response from judge"}

    async for message in query(
        prompt=f"""
        You are a strict validation judge for the ARMA matching step of a surgical NLP pipeline.

        AGENT OUTPUT:
        {agent_output}

        RUBRIC:
        1. At least {expected_match_count} PIDs must have been matched.
        2. At least {expected_match_count} .txt files must have been copied.
        3. Any unmatched PIDs must be explicitly reported.
        4. Files must have been copied to a directory containing "ARMA Text Files".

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
        verdict = await arma_agent_judge(
            agent_output="33 PIDs matched. 33 .txt files copied to OBGYN_agent/OBGYN_agent ARMA/ARMA Text Files/. 1 unmatched PID: 96066 (2013-12-29).",
            expected_match_count=30
        )
        print("Test PASS:", verdict)

        # Test with a failing output
        verdict = await arma_agent_judge(
            agent_output="10 PIDs matched. 10 files copied.",
            expected_match_count=30
        )
        print("Test FAIL:", verdict)

    asyncio.run(main())
