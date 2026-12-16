# SPDX-License-Identifier: MIT
import random,itertools,hashlib,zlib,json
from core import repair
r=random.Random(12013)
def digest(f):return hashlib.sha256(f).digest()
def inject(data,holes,xs):
    out=bytearray(data)
    for (o,l),x in zip(holes,xs):out[o:o+l]=x
    return bytes(out)
stats={}
for i in range(80):
    holes=[]; pools=[]; data=b''
    for j in range(4):
        l=r.randint(1,24)
        data+=r.randbytes(r.randrange(10))
        holes.append((len(data),l));data+=bytes(l)
        pools.append(list(dict.fromkeys(r.randbytes(l) for _ in range(r.randint(1,6)))))
    if i%2: data+=r.randbytes(655)
    targets=[inject(data,holes,x) for x in itertools.product(*pools)]
    selected=r.choice(targets)
    crc=zlib.crc32(selected)
    for correct in (True,False):
        sha=digest(selected) if correct else bytes(32)
        restored,meta=repair(data,holes,pools,crc,sha)
        assert meta['crc_hits']==sum(zlib.crc32(a)==crc for a in targets)
        assert restored==(selected if correct else None)
stats['exhaustive_positive_negative']=160
# Force a true duplicate in the left-hand pair table.
seen={}
for i in range(500000):
    w=r.randbytes(8)
    k=zlib.crc32(w)
    if k in seen and seen[k]!=w:break
    seen[k]=w
else:raise AssertionError('no collision')
data=bytes(32); holes=[(8*i,8) for i in range(4)]
pools=[[w,seen[k]],[b'b'*8],[b'c'*8],[b'd'*8]]
for target in itertools.product(*pools):
    f=inject(data,holes,target)
    answer,meta=repair(data,holes,pools,zlib.crc32(f),digest(f))
    assert meta['sha_checks']==2 and answer==f
stats['duplicate_key']=[w.hex(),seen[k].hex()]
stats['duplicate_crc32']='%08x'%k
for stop in range(4):
    cut=pools.copy();cut[stop]=[]
    answer,meta=repair(data,holes,cut,zlib.crc32(f),digest(f))
    assert answer is None and meta['space']==0
stats['empty_pools']=4
print(json.dumps(stats,indent=2))
