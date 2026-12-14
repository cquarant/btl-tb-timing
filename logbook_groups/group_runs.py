"""Groups the runs of the test-beam logbook into sets with the same settings. Usage: python3 group_runs.py
(reads logbook_2026-12-01.csv, writes groups.csv and groups.md)"""
import csv, re
from itertools import groupby

REF = 'FE4519 (DM348, ASIC4)'
# conf -> (DUT, REF), from the CONF headers of the logbook sheet
MISLAB = 'FE4587 (ASIC{}; logged as FE3871, ALDO off ~0.25V)'
CONF = {'74.00': (MISLAB.format(6) + ' [beam on ASIC7]', 'FE4502 (DM317, ASIC4)'),
        '75.00': (MISLAB.format(7), 'FE4502 (DM317, ASIC4)'),
        '76.00': (MISLAB.format(7), REF),
        '77.00': ('FE4405 (PKU R,D)', REF), '79.00': ('FE4405 (PKU R,D)', REF),
        '80.00': ('FE3871 real (PKU A,R)', REF),
        '82.00': ('FE3966 (DM9000)', REF), '84.00': ('FE3959 (DM9003)', REF),
        '85.00': ('FE4008 (DM9005)', REF), '91.00': ('FE4008 (DM9005)', REF),
        '87.00': ('FE3904 (DM9001)', REF), '89.00': ('FE3903 (DM9004)', REF),
        '93.00': ('FE3799 (DM9002)', REF),
        '95.00': ('FE4519 (DM348, ASIC4) @45deg', 'FE4587 (ASIC7) @52deg')}
CONF.update({c: ('FE4587 (PKU AA)', REF) for c in ('78.00', '81.00', '83.00', '86.00', '88.00', '90.00', '92.00', '94.00')})

# first run of the block -> (MCP readout, reason). * = inferred, not written explicitly
READOUT = [
    (3807, 'before digitizer', 'before "Digitizer Included in H4DAQ"'),
    (3920, 'digitizer', '"Digitizer Included in H4DAQ"'),
    (3970, 'unclear', '"we remove the MCP and digitizer in the following runs"; then MCP HV removed; no readout stated'),
    (3989, 'absent', 'runs 3989-3994: no MCP (external information, not in the log)'),
    (3995, 'unclear', '"we remove the MCP and digitizer in the following runs"; then MCP HV removed; no readout stated'),
    (4022, 'unclear', '"MCP in", but readout not stated'),
    (4076, 'digitizer', 'runs 4076-4100: MCP read by the digitizer (external information, not in the log)'),
    (4101, 'unclear', 'as from 4022: readout not stated'),
    (4173, 'scope', '"oscilloscope" (CONF 83)'),
    (4193, 'unclear', 'CONF 84-85: not stated, between two CONF with the scope'),
    (4237, 'scope', '"oscilloscope" (CONF 86)'),
    (4248, 'unclear', 'CONF 87: not stated'),
    (4268, 'digitizer', '"digitizer" (CONF 88)'),
    (4289, 'unclear', 'CONF 89: not stated (probably digitizer, as CONF 88 and 90)'),
    (4303, 'digitizer*', 'CONF 90: inferred from "digitizer disabled" at 4361'),
    (4361, 'scope', '"digitizer disabled. triggered by the scope"'),
    (4368, 'scope', 'runs 4368, 4369, 4371 (v_max): MCP read by the scope (external information, not in the log)'),
    (4378, 'unclear', 'CONF 91-94: not stated'),
    (4391, 'digitizer', 'run 4391: MCP read by the digitizer (external information, not in the log)'),
    (4392, 'unclear', 'CONF 91-94: not stated'),
    (4404, 'digitizer', 'runs 4404-4409: MCP read by the digitizer (external information, not in the log)'),
    (4427, 'digitizer', '"Wire chambers + MCP read by digitizer"'),
    (4441, 'scope', '"oscilloscope"'),
    (4479, 'digitizer', '"digitizer"'),
    (4488, 'unclear', '"MCP photonis #1": readout not stated'),
    (4490, 'scope', '"MCP oscilloscope config"'),
    (4517, 'scope*', '"photonis tests", scope channels in the comments of 4521-4528'),
    (4529, 'digitizer', '"moving to digitizer"'),
    (4530, 'unclear', '"forgot to include digitizer": MCP not read'),
    (4531, 'digitizer', '"moving to digitizer"')]

NOTES = {3810: 'attGain uncertain: "comment attgain in .ini"', 3811: 'logged attGain=0 but comment "set attgain to 7"',
         3820: 'RED alarm', 3873: 'logged twice (ithE 4 and 6)', 4036: 'empty row in the log (MCP alignment)',
         3970: 'unclear whether the digitizer is already removed here', 4146: 'same settings as 4150 but only ith1=3',
         4128: 'empty spills', 4143: 'central spills empty', 4150: 'spills 20-29 missing',
         4174: 'delayE logged 0b11111111 (8 bits), read as 0b1111111', 4175: 'delayE logged 0b11111111 (8 bits), read as 0b1111111',
         4249: 'delayE maybe wrong: at 4258 the log says it was 0b0111111', 4252: 'OV 3.00 set by mistake',
         4304: 'empty row in the log', 4324: 'ithE=1 (the others 20)', 4340: 'logged twice', 4463: 'logged twice',
         4335: 'energy peak too high with attGain=1', 4400: 'delayE and attGain too low',
         4477: 'RAW DELETED', 4516: 'last spills empty', 4511: 'stopped with ctrl+c', 4529: 'muons',
         4521: 'the scope does not save C3 and C4', 4303: 'ithE=5 probably wrong'}
for lo, hi, t in [(4013, 4022, 'wrong config ("bad runs")'), (4173, 4175, 'wrong DAQ config according to the log'),
                  (4457, 4467, 'wrong range_e'), (4218, 4220, 'no DUT data (valid for REF+MCP)'),
                  (4294, 4296, '"wrong delayE"'), (4386, 4389, 'very low energy'),
                  (3941, 3952, '"ithE scan for DUT" but fixedAsic=7'), (3989, 3994, 'ith1 empty in the log, 10 from external information')]:
    for r in range(lo, hi + 1):
        NOTES[r] = '; '.join(filter(None, [NOTES.get(r), t]))

ITH1 = {r: '10' for r in range(3989, 3995)}   # empty in the log; 10 from external information


def readout(run):
    return [x for x in READOUT if x[0] <= run][-1]

def thr(v):
    v = v.replace(', not used', '').strip()
    if not v: return 'empty'
    return 'scan' if not v.isdigit() and v != 'not used' else v

rows, conf, fixed_asic = [], None, ''
for r in csv.reader(open('logbook_2026-12-01.csv', newline='')):
    s = [c.strip() for c in r]
    if s[0].startswith('CONF'):
        conf = s[0].split()[1]
    if not s[0].isdigit():
        continue
    run, dq = int(s[0]), s[6]
    wrong = ' (wrong version: CONF 84)' if 'wrong version' in dq else ''
    asic4 = 'ASIC 7 fixed' in dq or any('fixedAsic = 7' in c for c in s)
    scanned = 'ASIC4 scanned, ASIC7 fixed' if asic4 else ''
    base = re.split(r'[; (]', dq)[0].replace('.ini', '')
    ov = 'scan' if 'scan' in s[7] else s[7] or 'empty'
    delay = s[12].split(' ')[0].replace('0b11111111', '0b1111111') or 'empty'
    i1, i2 = thr(s[8]), thr(s[9])
    i1 = ITH1.get(run, i1)
    dut, ref = CONF[conf]
    key = (dut, ref, readout(run)[1], (base or 'empty') + wrong, scanned, ov, delay, s[13] or 'empty', i1, i2)
    angle = s[5].replace(' deg', '')
    rows.append((key, run, conf, angle, s[10], '/'.join((s[14], s[16], s[17], s[19].replace('0b', ''), s[20])) if s[14] else ''))

groups = {}
for x in rows:
    groups.setdefault(x[0], []).append(x)

uniq = lambda it: list(dict.fromkeys(i for i in it if i))
def runs_txt(rs):  # full list: a range would include runs that are not in the log
    return ' '.join(map(str, sorted(set(rs))))

out = []
for k, m in groups.items():
    rs = [x[1] for x in m]
    out.append(dict(zip(('DUT', 'REF', 'MCP', 'DAQ', 'scanned', 'OV', 'delayE', 'attGain', 'ith1', 'ith2'), k),
        n=len(set(rs)), run=runs_txt(rs), CONF=' '.join(uniq(x[2][:2] for x in m)), angle=' '.join(uniq(x[3] for x in m)),
        ithE=' ; '.join(uniq(x[4] for x in m)), fixed=' ; '.join(uniq(x[5] for x in m)),
        note=' | '.join(f'{t}: {" ".join(str(r) for r in sorted(set(rs)) if t in NOTES.get(r, ""))}'
                        for t in uniq(p for r in rs for p in NOTES.get(r, '').split('; ')))))
# sorted by first run, keeping DUT+REF+readout+DAQ together
first, last = {}, {}
sec = lambda g: (g['DUT'], g['REF'], g['MCP'], g['DAQ'], g['scanned'])
for g in out:
    first[sec(g)] = min(first.get(sec(g), 9999), int(g['run'][:4]))
top = {}
for g in out:
    top[g['DUT']] = min(top.get(g['DUT'], 9999), int(g['run'][:4]))
out.sort(key=lambda g: (top[g['DUT']], first[sec(g)], int(g['run'][:4])))
# frozen numbering: a group with the same runs as in groups.csv keeps its G (outputs already made),
# a new group takes the first free number after the largest one
try:
    old = {g['run']: int(g['G']) for g in csv.DictReader(open('groups.csv'))}
except FileNotFoundError:
    old = {}
nxt = max(old.values(), default=0)
for g in out:
    if g['run'] not in old:
        nxt += 1
    g['G'] = old.get(g['run'], nxt)
assert len({g['G'] for g in out}) == len(out)

# self-check: every logged run in exactly one group, none lost
logged = {int(m[1]) for m in re.finditer(r'^(\d{4}),', open('logbook_2026-12-01.csv').read(), re.M)}
assert logged == {int(r) for g in out for r in g['run'].split()}
assert sum(len(m) for m in groups.values()) == len(rows)

cols = ['G', 'DUT', 'REF', 'MCP', 'DAQ', 'scanned', 'OV', 'delayE', 'attGain', 'ith1', 'ith2', 'n', 'run', 'CONF', 'angle', 'ithE', 'fixed', 'note']
with open('groups.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(sorted(out, key=lambda g: g['G']))

with open('groups.md', 'w') as f:
    p = lambda *a: print(*a, file=f)
    p(f'# Run groups ({len(logged)} runs, {len(out)} groups)\n')
    p('A group = runs with the same DUT, REF, MCP readout, DAQ config and settings: they can be merged in one cfg. `fixed` = settings of the fixed module: OV/ith2/ithE/delayE/attGain. `*` = MCP readout inferred. "scan" = at least one value changes within the run.\n')
    p('## MCP readout: where it comes from\n\n| from run | readout | reason |\n|---|---|---|')
    for a, b, c in READOUT: p(f'| {a} | {b} | {c} |')
    for dut, gs in groupby(out, key=lambda g: g['DUT']):
        p(f'\n## DUT {dut}')
        for k, ss in groupby(gs, key=sec):
            p(f'\n### REF {k[1]} · MCP: {k[2]} · `{k[3]}`' + (f' · {k[4]}' if k[4] else ''))
            p('\n| G | OV | delayE | attGain | ith1 | ith2 | n | run | CONF | angle | ithE | fixed | note |\n' + '|---' * 13 + '|')
            for g in ss:
                p('| ' + ' | '.join(str(g[c]).replace('|', '/') for c in ['G', 'OV', 'delayE', 'attGain', 'ith1', 'ith2', 'n', 'run', 'CONF', 'angle', 'ithE', 'fixed', 'note']) + ' |')
print(len(rows), 'rows,', len(logged), 'runs,', len(out), 'groups')
