"""Single entry point for reproducible experiments and draft evidence exports.

--draft-only reuses verified results; --all resumes the complete experiment.
This exports evidence/figures, not student report prose or interpretations.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def run(script,*arguments):
    print('RUN',script,*arguments,flush=True)
    subprocess.run([sys.executable,'-X','utf8','-u',str(ROOT/script),*arguments],cwd=ROOT,check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--draft-only',action='store_true')
    mode.add_argument('--all',action='store_true')
    mode.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    if args.all:
        run('prepare_xai_inputs.py')
        run('xai_study.py','--stage','all')
        for script in ['xai_diagnostics.py','xai_noise_scores.py','xai_physics_probe.py','xai_report.py']:
            run(script)
    else:
        run('prepare_xai_inputs.py','--check-only')
    run('xai_verify.py')
    if not args.verify_only:
        run('xai_draft_materials.py')
        run('validate_draft_materials.py')
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
