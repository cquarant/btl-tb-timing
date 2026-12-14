#!/usr/bin/env python3
"""HTCondor DAG of run_pipeline.py for several cfgs: presel (one job per REF bar) and mcpreco in parallel, then
calib_energy -> (calib_dut_mcp, calib_ref_mcp in parallel) -> calib_mcp -> triangulation. The triangulation waits for the
calib_mcp of the 'mcpCalib' label. Labels without the MCP: calib_energy -> triangulation (dutref_triangulation.py). Default
steps as run_pipeline.py (no calib_dutref); --steps forces a list for every cfg.

    python3 submit_groups.py cfg/G7*.cfg            (--dry-run writes the DAG without submitting it)
    python3 submit_groups.py cfg/G7*.cfg --steps mcpreco calib_mcp triangulation   (only the MCP part)
"""
import argparse
import subprocess
from pathlib import Path

import preliminary_selection as ps
import tri_io
from run_pipeline import STEPS

HERE = Path(__file__).resolve().parent
WORK = Path(tri_io.CONDOR_WORK)
SUB = f'''executable = {HERE}/condor_step.sh
arguments = $(args)
output = {WORK}/log/$(name).out
error = {WORK}/log/$(name).err
log = {WORK}/log/dag_jobs.log
request_cpus = $(cpus)
request_memory = $(mem)
environment = "TRI_NPZ={tri_io.NPZ} TRI_WWW={tri_io.WWW} TRI_ENERGY_CALIB={tri_io.ENERGY_CALIB}"
MY.SendCredential = True
MY.WantOS = "el9"
transfer_output_files = ""
+JobFlavour = "$(flavour)"
queue
'''


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cfgs', nargs='+')
    p.add_argument('--steps', nargs='+', choices=STEPS, default=None, help='steps to run (the others must be done)')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--dag', default='groups', help='DAG name in the work folder (another name keeps the log of groups.dag)')
    a = p.parse_args()
    (WORK / 'log').mkdir(parents=True, exist_ok=True)
    (WORK / 'step.sub').write_text(SUB)
    lines, labels, cal, with_mcal = [], set(), {}, set()

    def job(name, args, cpus, mem, flavour='workday'):
        lines.extend([f'JOB {name} {WORK}/step.sub', f'VARS {name} name="{name}" args="{args}" cpus="{cpus}" mem="{mem}" flavour="{flavour}"',
                      f'RETRY {name} 1'])
        return name

    for f in a.cfgs:
        f = Path(f).resolve()
        c = ps.read_cfg(f)
        runs = ps.parse_runs(c['runs'])
        label = ps.run_label(runs, c)
        nid = label.replace('.', 'p')                 # no dots in the DAG node names
        labels.add(label)
        cal[label] = c.get('mcpCalib', [label])[0]
        big = len(runs) > 10                          # selection memory grows with the number of events
        has_mcp = c.get('mcp', ['no'])[0] == 'yes'
        steps = a.steps or [s for s in STEPS if s != 'calib_dutref']
        if not has_mcp:
            steps = [s for s in steps if s not in ('mcpreco', 'calib_dut_mcp', 'calib_ref_mcp', 'calib_mcp')]
        first = [job(f'{nid}_presel{r:02d}', f'--cfg {f} --steps presel --refs {r}', 6 if big else 2, '18GB' if big else '6GB')
                 for r in ps.REF_BARS] if 'presel' in steps else []
        if 'mcpreco' in steps:
            # scope: ~50 s per spill on the batch nodes, > 8 h for ~600 spills
            first.append(job(f'{nid}_mcpreco', f'--cfg {f} --steps mcpreco', 2, '6GB', 'tomorrow'))
        stage = lambda *ss: [job(f'{nid}_{s}', f'--cfg {f} --steps {s}', 1, '3GB') for s in ss if s in steps]
        stages = [first, stage('calib_energy'), stage('calib_dut_mcp', 'calib_ref_mcp'), stage('calib_dutref'),
                  stage('calib_mcp'), stage('triangulation')]
        stages = [st for st in stages if st]
        if {'calib_mcp', 'triangulation'} <= set(steps):
            with_mcal.add(label)
        lines += [f'PARENT {" ".join(x)} CHILD {" ".join(y)}' for x, y in zip(stages, stages[1:])]
    for label, src in cal.items():
        if src != label and src in with_mcal and label in with_mcal:
            lines.append(f'PARENT {src.replace(".", "p")}_calib_mcp CHILD {label.replace(".", "p")}_triangulation')
    dag = WORK / f'{a.dag}.dag'
    dag.write_text('\n'.join(lines) + '\n')
    print(f'{dag}: {sum(l.startswith("JOB") for l in lines)} jobs')
    if not a.dry_run:
        subprocess.run(['condor_submit_dag', '-f', str(dag)], check=True, cwd=WORK)


if __name__ == '__main__':
    main()
