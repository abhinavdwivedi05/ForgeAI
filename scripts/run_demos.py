"""Execute both complete ForgeAI demonstrations end to end."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.factory import ForgeFactory
from scripts.generate_demo_data import generate_demo1_hr, generate_demo2_procurement


def run_demo(name: str, data_dir: Path, artifacts_dir: Path) -> None:
    print(f"\n{'=' * 70}")
    print(f"RUNNING {name}")
    print(f"Docs: {data_dir} -> Artifacts: {artifacts_dir}")
    print(f"{'=' * 70}")

    brief = (data_dir / "brief.txt").read_text(encoding="utf-8").strip()
    factory = ForgeFactory()
    result = factory.run(
        brief=brief,
        document_folder=data_dir,
        output_dir=artifacts_dir,
        unattended=True,
        min_eval_cases=20,
        max_opt_iterations=3,
        progress_cb=lambda msg: print(f"  [ForgeAI] {msg}"),
    )

    rep = result.final_report
    print(f"\nCompleted {name}:")
    print(f"  Agent Name      : {rep.agent_name}")
    print(f"  Attached Tools  : {[t.name for t in rep.agent_definition.tools]}")
    print(f"  Eval Cases      : {len(result.eval_set.cases)}")
    print(f"  Initial Score   : {rep.initial_evaluation.overall_score:.3f} ({rep.initial_evaluation.pass_rate:.1%})")
    print(f"  Final Score     : {rep.final_score:.3f} ({rep.final_pass_rate:.1%})")
    print(f"  Iterations Run  : {result.optimization_log.iterations_executed}")
    print(f"  Stopped Reason  : {rep.stopped_reason}")
    print(f"  Remaining Fails : {len(rep.remaining_failures)}")


def main() -> None:
    d1 = generate_demo1_hr()
    d2 = generate_demo2_procurement()
    run_demo("DEMO 1: HR Policy Assistant", d1, ROOT / "artifacts" / "demo1_hr")
    run_demo("DEMO 2: Ship-Spares Procurement Assistant", d2, ROOT / "artifacts" / "demo2_procurement")


if __name__ == "__main__":
    main()
