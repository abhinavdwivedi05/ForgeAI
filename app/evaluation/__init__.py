"""Evaluation generation and automated judging (Requirements 4 & 5)."""

from app.evaluation.eval_generator import EvalGenerator
from app.evaluation.judge import AutomatedJudge

__all__ = ["AutomatedJudge", "EvalGenerator"]
