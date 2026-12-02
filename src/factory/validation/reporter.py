"""Stage 5 auditable JSON and Markdown evidence report generator."""

from __future__ import annotations

from pathlib import Path

from factory.models import EvidenceReport


def write_evidence_report(report: EvidenceReport, report_dir: Path) -> tuple[Path, Path]:
    """Write `evidence_report.json` and `evidence_report.md` with Unix LF endings."""
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "evidence_report.json"
    md_path = report_dir / "evidence_report.md"

    with open(json_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(report.model_dump_json(indent=2) + "\n")

    lines: list[str] = [
        f"# Coding Task Factory — Evidence Report (`{report.run_id}`)",
        "",
        f"- **Created At (UTC):** `{report.created_at}`",
        f"- **Repository:** `{report.repo_source}`",
        f"- **Pinned Commit:** `{report.base_commit}`",
        f"- **Tasks Requested / Proposed / Approved / Synthesized / Validated:** "
        f"`{report.tasks_requested}` / `{report.tasks_proposed}` / `{report.tasks_approved}` / "
        f"`{report.tasks_synthesized}` / `{report.tasks_validated_passed}`",
        "",
        "## LLM Usage & Cost Telemetry",
        "",
        f"- **Provider:** `{report.llm_usage.provider}`",
        f"- **Worker Model:** `{report.llm_usage.worker_model}` | **Planner Model:** `{report.llm_usage.planner_model}`",
        f"- **Total Calls:** `{report.llm_usage.total_calls}`",
        f"- **Tokens (Prompt / Completion / Cache Write / Cache Read / Thought):** "
        f"`{report.llm_usage.prompt_tokens}` / `{report.llm_usage.completion_tokens}` / "
        f"`{report.llm_usage.cache_creation_tokens}` / `{report.llm_usage.cache_read_tokens}` / "
        f"`{report.llm_usage.thought_tokens}`",
        f"- **Estimated Cost (USD):** `${report.llm_usage.estimated_cost_usd:.4f}`",
        "",
        "## Validated Harbor Task Packages",
        "",
    ]

    if not report.task_evidences:
        lines.append("_No tasks were compiled in this run._")
    else:
        for ev in report.task_evidences:
            status_badge = "PASS" if ev.overall_passed else "FAIL"
            lines.append(f"### `{ev.task_slug}` — **{status_badge}**")
            lines.append(f"- Package Directory: `{ev.package_dir}`")
            if ev.reward_txt_value:
                lines.append(f"- Oracle `reward.txt`: `{ev.reward_txt_value}` | `reward.json`: `{ev.reward_json}`")
            lines.append("")
            lines.append("| Gate | Result | Duration (s) | Detail |")
            lines.append("|---|---|---|---|")
            for g in ev.gates:
                res_str = "PASS" if g.passed else "FAIL"
                detail_clean = g.detail.replace("\n", " ").replace("|", "\\|")[:180]
                lines.append(f"| `{g.name}` | {res_str} | {g.duration_sec:.2f} | {detail_clean} |")
            lines.append("")

    if report.rejected_drafts:
        lines.extend(["## Rejected Candidate Drafts (Stage 2 Critic)", ""])
        for rej in report.rejected_drafts:
            lines.append(f"- **`{rej.get('task_id')}`**: {rej.get('rejection_reason')}")
        lines.append("")

    with open(md_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")

    return json_path, md_path
