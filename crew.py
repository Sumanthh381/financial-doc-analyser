"""
CrewAI crew orchestration — wires agents, tasks, and tools together.

BUGS FIXED:
1. Crew `process` was set to Process.hierarchical without a `manager_llm` — raises ValueError
2. `kickoff()` was called with no arguments even though tasks require document_path
3. Result from `kickoff()` was treated as a string but is a CrewOutput object in v0.28+
"""

import json
import os
from crewai import Crew, Process

from src.tasks.financial_tasks import create_tasks
from src.config import settings


def run_analysis(document_path: str) -> dict:
    """
    Run the full financial document analysis crew.

    Args:
        document_path: Absolute or relative path to the document file.

    Returns:
        dict with keys: report, extracted_data, metrics, sentiment
    """
    if not os.path.exists(document_path):
        raise FileNotFoundError(f"Document not found: {document_path}")

    tasks, agents = create_tasks(document_path)

    crew = Crew(
        agents=list(agents.values()),
        tasks=tasks,
        # BUG FIX: Process.hierarchical requires manager_llm; use sequential for simplicity
        process=Process.sequential,
        verbose=True,
        # BUG FIX: memory=True without embedder config causes AttributeError
        memory=False,
    )

    # BUG FIX: kickoff() returns CrewOutput object in crewai>=0.28, not a plain string
    crew_output = crew.kickoff()

    # Safely extract the final report
    if hasattr(crew_output, "raw"):
        report_text = crew_output.raw
    elif hasattr(crew_output, "result"):
        report_text = crew_output.result
    else:
        report_text = str(crew_output)

    # Extract intermediate task outputs
    task_outputs = {}
    if hasattr(crew_output, "tasks_output"):
        for i, task_out in enumerate(crew_output.tasks_output):
            raw = task_out.raw if hasattr(task_out, "raw") else str(task_out)
            # Try to parse JSON outputs from extraction and metrics tasks
            if i < 3:
                try:
                    task_outputs[i] = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    task_outputs[i] = raw
            else:
                task_outputs[i] = raw

    return {
        "report": report_text,
        "extracted_data": task_outputs.get(0),
        "metrics": task_outputs.get(1),
        "sentiment": task_outputs.get(2),
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m src.crew <path_to_document>")
        sys.exit(1)

    path = sys.argv[1]
    print(f"\n🚀 Starting financial analysis for: {path}\n")

    config_warnings = settings.validate_config()
    for warning in config_warnings:
        print(f"⚠️  CONFIG WARNING: {warning}")

    result = run_analysis(path)
    print("\n" + "=" * 60)
    print("ANALYSIS REPORT")
    print("=" * 60)
    print(result["report"])
