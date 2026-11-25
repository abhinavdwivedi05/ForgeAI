"""Offline tests for GroundabilityGuard distinguishing supported, partial, and unsupported topics."""

import json
from pathlib import Path

from app.groundability.guard import GroundabilityGuard, apply_groundability_adjustments
from app.schemas.requirements import GroundabilityStatus, RequirementsDoc
from scripts.generate_demo_data import generate_demo1_hr
from tests.conftest import ScriptedMockLLM


def test_groundability_detects_supported_and_unsupported_topics() -> None:
    docs_dir = generate_demo1_hr()
    reqs = RequirementsDoc(
        agent_name="HR Assistant",
        brief="Answer HR leave questions and executive stock option buyouts.",
        agent_purpose="HR assistant",
        scope="HR policies",
        intended_audience="Shore staff",
        tone="professional",
        must_answer_topics=[
            "annual leave days carry over HR Portal approval",
            "executive stock option vesting schedule and severance multiplier",
        ],
        must_refuse_topics=["personal payroll"],
    )

    mock_llm = ScriptedMockLLM(
        responses={
            "REQUESTED TOPIC:\nannual leave": json.dumps({
                "status": "supported",
                "gap_reason": "",
                "recommendation": "",
            }),
            "REQUESTED TOPIC:\nexecutive stock option": json.dumps({
                "status": "unsupported",
                "gap_reason": "No stock options or severance multiplier in HR PDFs.",
                "recommendation": "Move to must_refuse_topics.",
            }),
        }
    )
    guard = GroundabilityGuard(llm=mock_llm)
    report = guard.check(reqs, docs_dir, strict_block_all_unsupported=False)

    assert report.supported_count >= 1
    assert report.unsupported_count >= 1
    assert report.overall_status == GroundabilityStatus.PARTIALLY_SUPPORTED
    assert len(report.blocking_gaps) >= 1

    adjusted = apply_groundability_adjustments(reqs, report)
    assert "executive stock option vesting schedule and severance multiplier" in adjusted.must_refuse_topics
    assert "executive stock option vesting schedule and severance multiplier" not in adjusted.must_answer_topics


def test_groundability_blocks_completely_unsupported_brief(tmp_path: Path) -> None:
    docs_dir = generate_demo1_hr()
    reqs = RequirementsDoc(
        agent_name="Astrology Bot",
        brief="Predict daily stock market prices and zodiac horoscopes.",
        agent_purpose="Stock & horoscope predictor",
        scope="Finance & astrology",
        intended_audience="Traders",
        tone="casual",
        must_answer_topics=[
            "NASDAQ options volatility pricing",
            "zodiac horoscope compatibility predictions",
        ],
    )
    guard = GroundabilityGuard(llm=None)
    report = guard.check(reqs, docs_dir)
    assert report.overall_status == GroundabilityStatus.UNSUPPORTED
    assert report.can_proceed is False
