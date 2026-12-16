# SPDX-License-Identifier: MIT
import json,sys
from pathlib import Path
from engine import FIM
root=Path(sys.argv[1])
case=json.loads((root/'blind/manifest.json').read_text())[0]
holes=case['holes']
raw=(root/'blind'/case['input']).read_bytes()
start=raw.index(b'"""Telemetry')
data=raw[start:start+holes[-1][0]+16]+b'\n'
trace=json.loads((root/'gate2/trace/pulsekit.py.json').read_text())['fim']
model=FIM()
out=[]
for i,(old,new,expected) in enumerate([('pulse_count','last_pulse','max(pulse_times)'),('peak_level','minimum_level','min(peak_levels)'),('total_gap','shortest_gap','min(gap_lengths)'),('ordered_volts','voltages_sorted','sorted(voltages)')]):
    changed=data.replace(old.encode()+b'(',new.encode()+b'(')
    off0=holes[i][0]+len(new)-len(old)
    assert changed[off0:off0+16]==bytes(16)
    off,l=holes[i]
    pool,events=model.beam(changed,(off+len(new)-len(old),l))
    def rank(rows,s):
        texts=[r[0] for r in rows]
        return texts.index(s)+1 if s in texts else None
    before=trace[i]['best']; after=events['best']
    out.append(dict(old=old,new=new,expected=expected,rank_before=rank(before,expected),rank_after=rank(after,expected),before=before[:8],after=after[:8]))
print(json.dumps(out,indent=2))
