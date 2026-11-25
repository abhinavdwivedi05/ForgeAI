"""Minimal Streamlit interface for ForgeAI factory and generated agent runner."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from app.config import PROJECT_ROOT, get_settings
from app.evaluation.eval_generator import EvalGenerator
from app.evaluation.judge import AutomatedJudge
from app.factory import GroundabilityBlockedError
from app.generator.agent_generator import AgentGenerator
from app.groundability.guard import GroundabilityGuard, apply_groundability_adjustments
from app.intake.interviewer import IntakeInterviewer
from app.llm.client import OllamaClient, OllamaUnavailableError
from app.optimizer.loop import CriticOptimizer
from app.reporting.reporter import ReportGenerator
from app.runner.agent_runner import AgentRunner


st.set_page_config(page_title="ForgeAI — The Agent That Builds Agents", layout="wide")
st.title("ForgeAI — The Agent That Builds Agents")

settings = get_settings()

tab_factory, tab_runner = st.tabs(["1. Agent Factory", "2. Run Generated Agent"])

with tab_factory:
    st.subheader("Input Brief & Document Folder")
    col1, col2 = st.columns(2)
    with col1:
        brief = st.text_area(
            "One-paragraph agent brief",
            value=(
                "I need an HR policy assistant for shore-based staff at Meridian Maritime Services "
                "that answers questions on leave, remote work, travel expenses, and benefits strictly from our policy documents."
            ),
            height=120,
        )
    with col2:
        docs_folder = st.text_input("Document folder path", value="data/demo1_hr")
        output_dir = st.text_input("Artifacts output folder", value="artifacts/ui_run")
        uploaded_files = st.file_uploader(
            "Or upload extra documents into folder", accept_multiple_files=True
        )
        if uploaded_files:
            target_dir = Path(docs_folder)
            if not target_dir.is_absolute():
                target_dir = PROJECT_ROOT / target_dir
            target_dir.mkdir(parents=True, exist_ok=True)
            for uf in uploaded_files:
                (target_dir / uf.name).write_bytes(uf.read())
            st.success(f"Saved {len(uploaded_files)} file(s) to {target_dir}")

    resolved_docs = Path(docs_folder)
    if not resolved_docs.is_absolute():
        resolved_docs = PROJECT_ROOT / resolved_docs
    resolved_out = Path(output_dir)
    if not resolved_out.is_absolute():
        resolved_out = PROJECT_ROOT / resolved_out

    if st.button("Step 1: Inspect Docs & Generate Clarifying Questions"):
        llm = OllamaClient(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout=settings.ollama_timeout,
        )
        try:
            llm.check_health()
            interviewer = IntakeInterviewer(llm=llm, settings=settings)
            summaries, questions, notes = interviewer.inspect_and_propose_questions(
                brief, resolved_docs
            )
            st.session_state["summaries"] = summaries
            st.session_state["questions"] = questions
            st.session_state["notes"] = notes
        except Exception as exc:  # noqa: BLE001
            st.error(f"Intake failed: {exc}")

    if "questions" in st.session_state:
        st.markdown("### Clarifying Questions (max 5)")
        answers = {}
        for q in st.session_state["questions"]:
            answers[q.id] = st.text_input(
                f"[{q.id}] {q.question} ({q.reason})",
                value="Answer strictly from uploaded documents and refuse unsupported queries.",
                key=f"ans_{q.id}",
            )

        if st.button("Step 2: Build, Evaluate & Optimize Agent"):
            llm = OllamaClient(
                base_url=settings.ollama_base_url,
                model=settings.ollama_model,
                timeout=settings.ollama_timeout,
            )
            try:
                with st.spinner("Running requirements extraction, groundability guard, evals, and optimizer..."):
                    interviewer = IntakeInterviewer(llm=llm, settings=settings)
                    answered_qs = [
                        q.model_copy(update={"answer": answers[q.id]})
                        for q in st.session_state["questions"]
                    ]
                    reqs = interviewer.synthesize_requirements(
                        brief,
                        st.session_state["summaries"],
                        answered_qs,
                        st.session_state["notes"],
                    )
                    guard = GroundabilityGuard(llm=llm, settings=settings)
                    ground_rep = guard.check(reqs, resolved_docs)
                    st.session_state["reqs"] = reqs
                    st.session_state["groundability"] = ground_rep

                    if not ground_rep.can_proceed:
                        raise GroundabilityBlockedError(
                            "; ".join(ground_rep.blocking_gaps), ground_rep
                        )
                    adjusted = apply_groundability_adjustments(reqs, ground_rep)
                    gen = AgentGenerator(llm=llm, settings=settings)
                    init_agent = gen.generate(adjusted, ground_rep, resolved_docs)
                    eval_gen = EvalGenerator(llm=llm, settings=settings)
                    eval_set = eval_gen.generate(init_agent, resolved_docs, min_cases=20)
                    judge = AutomatedJudge(llm=llm, settings=settings)
                    opt = CriticOptimizer(llm=llm, judge=judge, settings=settings)
                    final_agent, opt_log = opt.optimize(init_agent, eval_set)
                    report = ReportGenerator.build(final_agent, ground_rep, opt_log)

                    resolved_out.mkdir(parents=True, exist_ok=True)
                    gen.save(final_agent, resolved_out / "agent_definition.json")
                    eval_gen.save(eval_set, resolved_out / "eval_set.json")
                    opt.save_log(opt_log, resolved_out / "optimization_log.json")
                    ReportGenerator.save(report, resolved_out)
                    st.session_state["final_report"] = report
                    st.session_state["agent_path"] = str(resolved_out / "agent_definition.json")
            except (OllamaUnavailableError, GroundabilityBlockedError) as exc:
                st.error(str(exc))

    if "reqs" in st.session_state:
        st.markdown("### Requirements Preview")
        st.json(st.session_state["reqs"].model_dump())

    if "groundability" in st.session_state:
        st.markdown("### Groundability Report")
        st.json(st.session_state["groundability"].model_dump())

    if "final_report" in st.session_state:
        rep = st.session_state["final_report"]
        st.markdown("### Optimization History & Final Scorecard")
        st.metric("Final Pass Rate", f"{rep.final_pass_rate:.1%}")
        st.metric("Final Overall Score", f"{rep.final_score:.3f}")
        st.dataframe([s.model_dump() for s in rep.per_iteration_scorecards])
        st.markdown(ReportGenerator.to_markdown(rep))

with tab_runner:
    st.subheader("Generic Agent Chat Runner")
    default_agent = st.session_state.get("agent_path", "artifacts/demo1_hr/agent_definition.json")
    agent_json_path = st.text_input("Path to agent_definition.json", value=default_agent)
    query = st.text_input("Ask the generated agent a question:")
    if st.button("Send Query") and query.strip():
        resolved_agent = Path(agent_json_path)
        if not resolved_agent.is_absolute():
            resolved_agent = PROJECT_ROOT / resolved_agent
        if not resolved_agent.exists():
            st.error(f"Agent definition not found: {resolved_agent}")
        else:
            try:
                runner = AgentRunner.from_json(resolved_agent)
                resp = runner.answer(query)
                st.markdown(f"**Refused:** `{resp.refused}` | **Latency:** `{resp.latency_ms:.0f} ms`")
                st.write(resp.answer)
                if resp.tool_calls:
                    st.json([t.model_dump() for t in resp.tool_calls])
                if resp.citations:
                    st.json([c.model_dump() for c in resp.citations])
            except Exception as exc:  # noqa: BLE001
                st.error(f"Execution error: {exc}")
