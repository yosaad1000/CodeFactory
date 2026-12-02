"""End-to-end 5-stage Coding Task Factory orchestrator with stage-level disk caching."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal

from factory.agents.critic import run_critic
from factory.agents.explorer import run_explorer
from factory.agents.oracle_builder import run_oracle_builder, run_oracle_fast
from factory.agents.planner import run_planner
from factory.agents.verifier_writer import run_verifier_fast, run_verifier_writer
from factory.cache import StageCache
from factory.config import FactoryConfig
from factory.harbor.compiler import compile_harbor_package
from factory.indexer.detector import index_repository
from factory.llm import LLMRouter
from factory.models import (
    EvidenceReport,
    OracleSynthesisResult,
    RepoBlueprint,
    RepoIndex,
    SynthesisBundle,
    TaskPlanningResult,
    TaskSpec,
    TaskValidationEvidence,
    VerifierSynthesisResult,
)
from factory.runtime.git_sandbox import GitSandbox
from factory.validation.gates import validate_harbor_package
from factory.validation.reporter import write_evidence_report


def run_factory_pipeline(
    *,
    repo_source: str,
    commit_sha: str | None = None,
    num_tasks: int = 1,
    config: FactoryConfig | None = None,
    run_docker: bool = True,
    synthesis_mode: Literal["fast", "agent"] = "fast",
    verify_local_tests: bool = False,
    force_stages: set[str] | None = None,
    dry_run: bool = False,
    progress_cb: Callable[[str], None] | None = None,
) -> tuple[EvidenceReport, Path, Path]:
    """Execute all 5 stages with per-stage disk caching and emit Harbor packages + evidence report."""
    cfg = config or FactoryConfig.from_env()
    log = progress_cb or (lambda _msg: None)
    forced = {s.strip().lower() for s in (force_stages or set()) if s.strip()}
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    out_root = cfg.output_dir.resolve()
    work_root = out_root / "_sandbox"
    cache_root = out_root / "cache"
    report_dir = out_root / "reports" / run_id
    tasks_dir = out_root / "tasks"
    report_dir.mkdir(parents=True, exist_ok=True)
    tasks_dir.mkdir(parents=True, exist_ok=True)

    sandbox = GitSandbox(work_root)
    llm = LLMRouter(cfg)
    try:
        log(f"[Stage 0] Resolving repository {repo_source}...")
        repo_root, pinned_sha = sandbox.prepare_repo(repo_source, commit_sha)
        cache = StageCache(cache_root, repo_source, pinned_sha)

        if dry_run:
            status = cache.status_summary()
            log(f"[Dry Run] Provider={cfg.provider} | Model={cfg.model_for()} | MaxCalls={cfg.max_llm_calls} | MaxCost=${cfg.max_cost_usd:.2f}")
            log(f"[Dry Run] Cache dir: {cache.cache_dir}")
            for k, present in status.items():
                log(f"  - {k}: {'CACHED (0 LLM calls)' if present else 'MISS (will call LLM)'}")
            planning_cached = cache.load("04_planning_result", TaskPlanningResult)
            if planning_cached:
                for spec in planning_cached.approved_tasks[:num_tasks]:
                    o_ok = (cache.load(f"05_oracle_{spec.task_id}", OracleSynthesisResult) or OracleSynthesisResult(task_id=spec.task_id, success=False)).success
                    v_ok = (cache.load(f"06_verifier_{spec.task_id}", VerifierSynthesisResult) or VerifierSynthesisResult(task_id=spec.task_id, success=False)).success
                    log(f"  - task `{spec.task_id}`: oracle={'CACHED' if o_ok else 'MISS'}, verifier={'CACHED' if v_ok else 'MISS'}")
            empty_report = EvidenceReport(
                run_id=run_id,
                repo_source=repo_source,
                base_commit=pinned_sha,
                tasks_requested=num_tasks,
                llm_usage=llm.stats,
            )
            jpath, mpath = write_evidence_report(empty_report, report_dir)
            return empty_report, jpath, mpath

        # Stage 1a: Deterministic Indexer (0 LLM tokens)
        repo_index = None if "index" in forced else cache.load("01_repo_index", RepoIndex)
        if repo_index is not None:
            log(f"[Stage 1a] Cache HIT for `repo_index` @ {pinned_sha[:10]}")
        else:
            log(f"[Stage 1a] Deterministic indexing @ {pinned_sha[:10]}...")
            repo_index = index_repository(repo_root, repo_source=repo_source, base_commit=pinned_sha)
            cache.save("01_repo_index", repo_index)
        (report_dir / "repo_index.json").write_text(repo_index.model_dump_json(indent=2), encoding="utf-8")

        # Stage 1b: Read-Only Explorer
        blueprint = None if "explorer" in forced else cache.load("02_repo_blueprint", RepoBlueprint)
        if blueprint is not None:
            log("[Stage 1b] Cache HIT for `repo_blueprint` (0 LLM calls)")
        else:
            log("[Stage 1b] Running Read-Only Explorer Agent...")
            blueprint = run_explorer(
                repo_root=repo_root,
                repo_index=repo_index,
                llm=llm,
                config=cfg,
                progress_cb=log,
            )
            cache.save("02_repo_blueprint", blueprint)
        (report_dir / "repo_blueprint.json").write_text(blueprint.model_dump_json(indent=2), encoding="utf-8")

        # Stage 2a & 2b: Planner + Critic
        planning = None if ("planner" in forced or "critic" in forced) else cache.load("04_planning_result", TaskPlanningResult)
        candidates = None if "planner" in forced else cache.load_list("03_candidates", TaskSpec)

        if planning is not None and planning.approved_tasks:
            log(f"[Stage 2] Cache HIT for `planning_result` ({len(planning.approved_tasks)} approved tasks, 0 LLM calls)")
            if candidates is None:
                candidates = list(planning.approved_tasks)
        else:
            if candidates is None or len(candidates) < num_tasks:
                log(f"[Stage 2a] Running Feature Task Planner ({num_tasks} candidates)...")
                candidates = run_planner(
                    repo_root=repo_root,
                    repo_index=repo_index,
                    blueprint=blueprint,
                    llm=llm,
                    config=cfg,
                    num_tasks=num_tasks,
                    progress_cb=log,
                )
                cache.save_list("03_candidates", candidates)  # type: ignore[arg-type]
            else:
                log(f"[Stage 2a] Cache HIT for {len(candidates)} candidate TaskSpec(s)")

            log("[Stage 2b] Running Rubric & Leakage Critic...")
            planning = run_critic(
                repo_root=repo_root,
                repo_index=repo_index,
                blueprint=blueprint,
                candidates=candidates[:num_tasks],
                llm=llm,
                config=cfg,
                progress_cb=log,
            )
            cache.save("04_planning_result", planning)
        (report_dir / "planning_result.json").write_text(planning.model_dump_json(indent=2), encoding="utf-8")

        evidences: list[TaskValidationEvidence] = []
        synthesized_count = 0

        for spec in planning.approved_tasks[:num_tasks]:
            oracle_key = f"05_oracle_{spec.task_id}"
            oracle_res = None if "oracle" in forced else cache.load(oracle_key, OracleSynthesisResult)
            if oracle_res is not None and oracle_res.success:
                log(f"[Stage 3a] Cache HIT for Oracle `{spec.task_id}` (0 LLM calls)")
            else:
                log(f"[Stage 3a] Synthesizing Oracle ({synthesis_mode} mode) for `{spec.task_id}`...")
                if synthesis_mode == "fast":
                    oracle_res = run_oracle_fast(
                        repo_root=repo_root,
                        base_commit=pinned_sha,
                        repo_index=repo_index,
                        blueprint=blueprint,
                        task_spec=spec,
                        instruction_md=spec.draft_instruction_md,
                        sandbox=sandbox,
                        llm=llm,
                        config=cfg,
                        verify_local_tests=verify_local_tests,
                        progress_cb=log,
                    )
                else:
                    oracle_res = run_oracle_builder(
                        repo_root=repo_root,
                        base_commit=pinned_sha,
                        repo_index=repo_index,
                        blueprint=blueprint,
                        task_spec=spec,
                        instruction_md=spec.draft_instruction_md,
                        sandbox=sandbox,
                        llm=llm,
                        config=cfg,
                        progress_cb=log,
                    )
                if oracle_res.success:
                    cache.save(oracle_key, oracle_res)
                else:
                    log(f"  ! Oracle failed for `{spec.task_id}`: {oracle_res.error}")
                    continue

            verifier_key = f"06_verifier_{spec.task_id}"
            verifier_res = None if "verifier" in forced else cache.load(verifier_key, VerifierSynthesisResult)
            if verifier_res is not None and verifier_res.success:
                log(f"[Stage 3b] Cache HIT for Verifier `{spec.task_id}` (0 LLM calls)")
            else:
                log(f"[Stage 3b] Synthesizing Black-Box Tests ({synthesis_mode} mode) for `{spec.task_id}`...")
                if synthesis_mode == "fast":
                    verifier_res = run_verifier_fast(
                        repo_root=repo_root,
                        base_commit=pinned_sha,
                        repo_index=repo_index,
                        blueprint=blueprint,
                        task_spec=spec,
                        instruction_md=spec.draft_instruction_md,
                        sandbox=sandbox,
                        llm=llm,
                        config=cfg,
                        solution_patch=oracle_res.solution_patch,
                        verify_local_tests=True,
                        progress_cb=log,
                    )
                else:
                    verifier_res = run_verifier_writer(
                        repo_root=repo_root,
                        base_commit=pinned_sha,
                        repo_index=repo_index,
                        blueprint=blueprint,
                        task_spec=spec,
                        instruction_md=spec.draft_instruction_md,
                        sandbox=sandbox,
                        llm=llm,
                        config=cfg,
                        solution_patch=oracle_res.solution_patch,
                        progress_cb=log,
                    )
                if verifier_res.success:
                    cache.save(verifier_key, verifier_res)
                else:
                    log(f"  ! Verifier failed for `{spec.task_id}`: {verifier_res.error}")
                    continue

            synthesized_count += 1
            bundle = SynthesisBundle(
                task_spec=spec,
                instruction_md=spec.draft_instruction_md,
                oracle=oracle_res,
                verifier=verifier_res,
            )

            log(f"[Stage 4] Compiling Harbor package for `{spec.task_id}`...")
            pkg_res = compile_harbor_package(
                bundle=bundle,
                repo_root=repo_root,
                repo_index=repo_index,
                output_tasks_dir=tasks_dir,
            )

            log(f"[Stage 5] Validating Harbor package `{pkg_res.task_slug}`...")
            ev = validate_harbor_package(
                package_dir=Path(pkg_res.package_dir),
                task_id=spec.task_id,
                task_slug=pkg_res.task_slug,
                run_docker=run_docker,
            )
            evidences.append(ev)

        report = EvidenceReport(
            run_id=run_id,
            repo_source=repo_source,
            base_commit=pinned_sha,
            repo_summary=blueprint.summary,
            tasks_requested=num_tasks,
            tasks_proposed=len(candidates or []),
            tasks_approved=len(planning.approved_tasks),
            tasks_synthesized=synthesized_count,
            tasks_validated_passed=sum(1 for e in evidences if e.overall_passed),
            rejected_drafts=planning.rejected_drafts,
            task_evidences=evidences,
            llm_usage=llm.stats,
        )
        json_path, md_path = write_evidence_report(report, report_dir)
        return report, json_path, md_path
    finally:
        llm.close()
