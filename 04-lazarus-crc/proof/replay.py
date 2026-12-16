# SPDX-License-Identifier: MIT
"""Independent standard-library replay of the saved wheel pools."""
import base64, csv, hashlib, io, json, sys, struct, zlib, zipfile
from pathlib import Path
from collections import defaultdict
from itertools import product
root=Path(sys.argv[1] if len(sys.argv)>1 else Path(__file__).resolve().parent)
name='pulsekit.py'
raw=(root/'damaged.whl').read_bytes()
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    f=z.getinfo(name)
    assert f.compress_type==zipfile.ZIP_STORED
    start=f.header_offset+30+sum(struct.unpack_from('<HH',raw,f.header_offset+26))
    data=raw[start:start+f.file_size]
    [sha]=[x[1] for x in csv.reader(io.StringIO(z.read('pulsekit-0.1.0.dist-info/RECORD').decode())) if x[0]==name]
    target=base64.urlsafe_b64decode(sha.split('=')[1]+'=')
holes=[(80,16),(139,16),(197,16),(256,16)]
pools=[[v[0].encode() for v in h['best']] for h in json.loads((root/'pools.json').read_text())['fim']]
crc=zlib.crc32(data)
delta=[]
for (o,l),pool in zip(holes,pools):
    assert len(set(pool))==len(pool)==256 and data[o:o+l]==bytes(l)
    assert all(len(x)==l for x in pool)
    delta.append([zlib.crc32(data[:o]+x+data[o+l:])^crc for x in pool])
table=defaultdict(list)
for i,j in product(range(256),repeat=2):
    table[delta[0][i]^delta[1][j]].append((i,j))
hits=0
match=[]
for k,m in product(range(256),repeat=2):
    for i,j in table.get(f.CRC^crc^delta[2][k]^delta[3][m],[]):
        rebuilt=bytearray(data)
        indices=[i,j,k,m]
        for (o,l),pool,v in zip(holes,pools,indices): rebuilt[o:o+l]=pool[v]
        assert zlib.crc32(rebuilt)==f.CRC
        hits+=1
        ok=hashlib.sha256(rebuilt).digest()==target
        print('Ranks', [v+1 for v in indices], 'CRC32 %08x'%f.CRC,'SHA256',ok)
        if ok: match.append(raw[:start]+rebuilt+raw[start+len(data):])
assert hits==2 and len(match)==1
assert match[0]==(root/'recovered.whl').read_bytes()==(root/'original.whl').read_bytes()
assert sum(a!=b for a,b in zip(raw,match[0]))==64
print('Whole wheel SHA256',hashlib.sha256(match[0]).hexdigest(),'diff 0 bytes')
