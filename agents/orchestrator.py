import asyncio
import os
import argparse
from datetime import datetime
from tasks.setup_agent import run_setup_agent
from judges.setup_agent_judge import setup_agent_judge
from tasks.config_agent import run_config_agent
from judges.config_agent_judge import config_agent_judge
from tasks.arma_agent import run_arma_agent
from judges.arma_agent_judge import arma_agent_judge

from tasks.processing_agent import run_processing_agent
from judges.processing_agent_judge import processing_agent_judge
from tasks.eval_agent import run_eval_agent
from judges.eval_agent_judge import eval_agent_judge

BASE_DIR = "/home/keyush06/partselect_agent/Aside: ML/Ablation studies & Eval"


def _write_log_md(specialty: str, dataset: str, run_start: datetime, log_lines: list):
    """Write a formatted markdown log file to the agent directory."""
    agent_dir = f"{BASE_DIR}/{specialty.upper()}_agent"
    os.makedirs(agent_dir, exist_ok=True)

    run_end = datetime.now()
    duration = run_end - run_start
    mins, secs = divmod(int(duration.total_seconds()), 60)
    hrs, mins = divmod(mins, 60)
    duration_str = f"{hrs}h {mins}m {secs}s" if hrs else f"{mins}m {secs}s"

    md_path = os.path.join(agent_dir, "pipeline_run_log.md")
    with open(md_path, "w") as f:
        f.write(f"# Pipeline Run Log — {specialty.upper()}\n\n")
        f.write(f"| Detail | Value |\n")
        f.write(f"|--------|-------|\n")
        f.write(f"| **Specialty** | `{specialty.upper()}` |\n")
        f.write(f"| **Dataset** | `{dataset}` |\n")
        f.write(f"| **Started** | {run_start.strftime('%Y-%m-%d %H:%M:%S')} |\n")
        f.write(f"| **Finished** | {run_end.strftime('%Y-%m-%d %H:%M:%S')} |\n")
        f.write(f"| **Duration** | {duration_str} |\n\n")
        f.write(f"---\n\n")
        f.write(f"## Run Log\n\n")

        current_section = None
        for timestamp, msg in log_lines:
            stripped = msg.strip()

            # Detect section headers from log messages
            if stripped.startswith("[1/5]"):
                current_section = "Setup Agent"
                f.write(f"### 1. Setup Agent\n\n")
            elif stripped.startswith("[2/5]"):
                current_section = "ARMA Agent"
                f.write(f"### 2. ARMA Matching Agent\n\n")
            elif "MRMA BRANCH" in stripped:
                f.write(f"### 3. MRMA Branch\n\n")
            elif "ARMA BRANCH" in stripped:
                f.write(f"### 4. ARMA Branch\n\n")
            elif "Config Agent" in stripped and current_section not in ("Setup Agent", "ARMA Agent"):
                f.write(f"#### Config Agent\n\n")
            elif "Processing Agent" in stripped:
                f.write(f"#### Processing Agent\n\n")
            elif "Evaluation Agent" in stripped:
                f.write(f"#### Evaluation Agent\n\n")
            elif "Pipeline complete" in stripped:
                f.write(f"---\n\n### Pipeline Complete\n\n")

            # Skip decorator lines (===, ---)
            if stripped and not all(c in "=─-" for c in stripped):
                # Format judge verdicts with emoji
                if "Judge:" in stripped:
                    if "PASS" in stripped:
                        f.write(f"- `{timestamp}` ✅ {stripped}\n")
                    elif "FAIL" in stripped:
                        f.write(f"- `{timestamp}` ❌ {stripped}\n")
                    else:
                        f.write(f"- `{timestamp}` {stripped}\n")
                elif "HALTED" in stripped:
                    f.write(f"- `{timestamp}` 🛑 **{stripped}**\n")
                elif "Branch complete" in stripped:
                    f.write(f"- `{timestamp}` ✅ **{stripped}**\n")
                elif stripped.startswith("Output:"):
                    f.write(f"\n<details>\n<summary>{timestamp} — Agent Output</summary>\n\n```\n{stripped}\n```\n\n</details>\n\n")
                elif stripped:
                    f.write(f"- `{timestamp}` {stripped}\n")

        f.write(f"\n---\n*Log generated automatically by the pipeline orchestrator.*\n")

    print(f"  [LOG] Markdown log saved to: {md_path}")


async def run_branch(specialty: str, dataset_type: str, input_dir: str, gtts_excel: str, log=print):
    """
    Runs Config → Processing (with retries) → Eval for a single dataset branch.
    dataset_type: "manual_redacted" or "auto_redacted"
    input_dir: path to .txt files (MRMA dir or ARMA Text Files dir)
    """
    label = "MRMA" if "manual" in dataset_type else "ARMA"
    files_count = len([f for f in os.listdir(input_dir) if f.endswith(".txt")])

    # ── Config ──
    log(f"\n  [{label}] Running Config Agent...")
    config_output = await run_config_agent(specialty, dataset_type, gtts_excel)
    log(f"  Output:\n{config_output}\n")

    config_verdict = await config_agent_judge(config_output, specialty, dataset_type)
    log(f"  Judge: {config_verdict['verdict']} — {config_verdict['reason']}")

    if config_verdict['verdict'] == 'FAIL':
        log(f"  {label} BRANCH HALTED: Config failed.")
        return False

    # ── Processing (up to 3 attempts) ──
    log(f"\n  [{label}] Running Processing Agent ({files_count} text files)...")
    for attempt in range(3):
        processing_output = await run_processing_agent(specialty, dataset_type)
        verdict = await processing_agent_judge(processing_output, files_count)

        if verdict["verdict"] == "PASS":
            log(f"  Judge: PASS — {verdict['reason']}")
            break

        log(f"  Attempt {attempt+1} failed: {verdict['reason']}")

    if verdict['verdict'] == 'FAIL':
        log(f"  {label} BRANCH HALTED: Processing failed after 3 attempts.")
        return False

    # ── Evaluation ──
    log(f"\n  [{label}] Running Evaluation Agent...")
    eval_output = await run_eval_agent(specialty, dataset_type)
    log(f"  Output:\n{eval_output}\n")

    eval_verdict = await eval_agent_judge(eval_output)
    log(f"  Judge: {eval_verdict['verdict']} — {eval_verdict['reason']}")

    if eval_verdict['verdict'] == 'FAIL':
        log(f"  {label} BRANCH HALTED: Evaluation failed.")
        return False

    log(f"  [{label}] Branch complete!")
    return True


async def run_pipeline(specialty: str, mrma_dir: str, gtts_excel: str, arma_mapping_file: str, dataset: str = "both", log_callback=None):
    _log = log_callback or print
    log_lines = []
    run_start = datetime.now()

    def log(msg):
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_lines.append((timestamp, str(msg)))
        _log(msg)

    log(f"\n{'='*60}")
    log(f"  Pipeline starting for specialty: {specialty.upper()} (dataset: {dataset})")
    log(f"{'='*60}\n")

    run_mrma = dataset in ("mrma", "both")
    run_arma = dataset in ("arma", "both")

    # ── Step 1: Setup (MRMA only) ─────────────────────────────
    if run_mrma:
        log("[1/5] Running Setup Agent...")
        setup_output = await run_setup_agent(specialty, mrma_dir)
        log(f"Output: {setup_output}...")

        ## we have to change the source for the text files.
        mrma_updated_dir = f"{BASE_DIR}/{specialty.upper()}_agent/{specialty.upper()}_agent MRMA/Manually Redacted Op Notes/"

        expected_file_count = len([f for f in os.listdir(mrma_updated_dir) if f.endswith('.txt')])
        verdict = await setup_agent_judge(setup_output, expected_file_count=expected_file_count)
        log(f"Judge: {verdict['verdict']} — {verdict['reason']}")

        if verdict['verdict'] == 'FAIL':
            log("PIPELINE HALTED: Setup failed.")
            return

    # ── Step 2: ARMA Matching (ARMA only) ─────────────────────
    arma_text_dir = f"{BASE_DIR}/{specialty.upper()}_agent/{specialty.upper()}_agent ARMA/ARMA Text Files"

    if run_arma:
        log("\n[2/5] Running ARMA Agent...")
        arma_output = await run_arma_agent(specialty, gtts_excel, mapping_file=arma_mapping_file)
        log(f"Output:\n{arma_output}\n")

        arma_file_count = len([f for f in os.listdir(arma_text_dir) if f.endswith(".txt")]) if os.path.exists(arma_text_dir) else 0
        arma_verdict = await arma_agent_judge(arma_output, expected_match_count=arma_file_count)
        log(f"Judge: {arma_verdict['verdict']} — {arma_verdict['reason']}")

        if arma_verdict['verdict'] == 'FAIL':
            log("PIPELINE HALTED: ARMA matching failed.")
            return

    # ── Step 3-5: MRMA Branch (Config → Processing → Eval) ───
    if run_mrma:
        log(f"\n{'─'*40}")
        log(f"  MRMA BRANCH")
        log(f"{'─'*40}")
        success = await run_branch(specialty, "manual_redacted", mrma_updated_dir, gtts_excel, log=log) ## passing the updated dir here which has the text files agent created.
        if not success:
            return

    # ── Step 3-5: ARMA Branch (Config → Processing → Eval) ───
    if run_arma:
        log(f"\n{'─'*40}")
        log(f"  ARMA BRANCH")
        log(f"{'─'*40}")
        success = await run_branch(specialty, "auto_redacted", arma_text_dir, gtts_excel, log=log)
        if not success:
            return

    log(f"\n{'='*60}")
    log(f"  Pipeline complete for: {specialty.upper()}")
    log(f"{'='*60}\n")

    # ── Write Markdown Log File ──────────────────────────────────
    _write_log_md(specialty, dataset, run_start, log_lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NLP Pipeline Orchestrator")
    parser.add_argument("--specialty", required=True, help="e.g. obgyn")
    parser.add_argument("--mrma-dir", required=True, help="Path to SOURCE folder with original MRMA .txt files")
    parser.add_argument("--gtts-excel", required=True, help="Path to the GTTS Excel file")
    parser.add_argument("--arma_mapping_file", required=True, help="Path to the PID mapping file for autoredacted")
    parser.add_argument("--dataset", default="both", choices=["mrma", "arma", "both"],
                        help="Which branch to run: mrma, arma, or both (default: both)")
    args = parser.parse_args()

    asyncio.run(run_pipeline(args.specialty, args.mrma_dir, args.gtts_excel, args.arma_mapping_file, args.dataset))
