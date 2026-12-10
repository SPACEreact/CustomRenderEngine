"""CLI: python -m scene_char_pipeline --phase N [options]

Runs the scripted part of one phase. Steps that go through MCP tools (gflow image
passes, Sculta prop modelling, Clay Graph) or a browser (Colab) are listed in
README.md; this entry point runs what can run headless and says what is left.
"""
import argparse
import subprocess
import sys

from . import config

PY = sys.executable


def run(script, *args):
    cmd = [PY, str(config.PKG / script), *map(str, args)]
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=config.CRE)


def phase1(a):
    p1 = config.phase_dir(1)
    if a.flow_project:
        run("common/harvest_flow_project.py", a.flow_project, p1 / "harvest")
    run("phase1/build_phase1.py", p1, a.spec or p1 / "passes.json")


def phase2(a):
    p1, p2 = config.phase_dir(1), config.phase_dir(2)
    if a.flow_project:
        run("common/harvest_flow_project.py", a.flow_project, p2 / "harvest")
    run("phase2/build_shell.py", p1, p2)
    run("phase2/finish_phase2.py", p1, p2, a.spec or p2 / "paint_map.json")


def phase3(a):
    nb = config.CRE / "colab" / "phase3_character.ipynb"
    run("phase3/build_nb.py", nb)
    print(f"\nNotebook written: {nb}\nNext (browser, see README Phase 3): upload it plus"
          f" inputs to {config.COLAB_DRIVE_INPUTS}, run on A100/L4, then copy the"
          f" Drive output folder into {config.phase_dir(3)}.")


def later(a):
    print(f"Phase {a.phase} is not scripted yet; follow README.md.")


def main():
    ap = argparse.ArgumentParser(prog="scene_char_pipeline")
    ap.add_argument("--phase", type=int, required=True, choices=range(1, 6))
    ap.add_argument("--flow-project", help="Google Flow project id to harvest first")
    ap.add_argument("--spec", help="phase1 passes.json / phase2 paint_map.json")
    a = ap.parse_args()
    {1: phase1, 2: phase2, 3: phase3}.get(a.phase, later)(a)


if __name__ == "__main__":
    main()
