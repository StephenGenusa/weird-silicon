# SPDX-License-Identifier: MIT
import re,json,random,sys,hashlib,zlib
from pathlib import Path
root=Path(sys.argv[1])
out=root/'random_inputs'
out.mkdir()
rng=random.Random(20261216)
cases=[]
for s in json.loads((root/'blind/manifest.json').read_text()):
    name=s['name']
    src=(root/'gold'/name).read_bytes()
    choices=[]
    for l in range(12,21):
        for i in range(len(src)-l+1):
            x=src[i:i+l]
            if b'\n' in x or len(x.strip())<10 or len(re.findall(rb'\w',x))<6: continue
            if b'"""' in src[src.rfind(b'\n',0,i)+1:src.find(b'\n',i)]: continue
            choices.append((i,l))
    for _ in range(1000):
        rng.shuffle(choices)
        holes=[]
        for i,l in choices:
            if all(i+l<=o or o+n<=i for o,n in holes): holes.append((i,l))
            if len(holes)==4: break
        if len(holes)==4: break
    assert len(holes)==4
    holes.sort()
    data=bytearray(src)
    for o,l in holes: data[o:o+l]=bytes(l)
    (out/name).write_bytes(data)
    cases.append(dict(name=name,input=name,holes=holes,crc='%08x'%zlib.crc32(src),sha=hashlib.sha256(src).hexdigest()))
(out/'manifest.json').write_text(json.dumps(cases,indent=2))
