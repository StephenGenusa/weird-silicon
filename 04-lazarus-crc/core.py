# SPDX-License-Identifier: MIT
import ctypes as c, hashlib, math, zlib
from pathlib import Path
from time import perf_counter
I=c.c_int*4
lib=c.CDLL(str(Path(__file__).resolve().with_name('join.so')))
lib.solve.argtypes=[c.c_char_p,c.c_int,I,I,I,c.c_char_p,c.c_uint32,c.c_char_p,I,c.POINTER(c.c_double)]

def repair(data,holes,lists,crc,sha):
    t=perf_counter()
    if len(data)>2**30 or len(sha)!=32 or len(holes)!=4 or len(lists)!=4:
        raise ValueError('expected four holes, SHA256 and <=1 GiB input')
    counts=list(map(len,lists))
    end=0
    for (o,l),rows in zip(holes,lists):
        if o<end or not 1<=l<=4096 or o+l>len(data) or data[o:o+l]!=bytes(l):
            raise ValueError('holes must be sorted, disjoint, in bounds and zero-filled')
        if len(rows)>1024 or len(set(rows))!=len(rows) or any(len(x)!=l for x in rows):
            raise ValueError('invalid candidates')
        end=o+l
    out=I(-1,-1,-1,-1)
    ts=(c.c_double*19)()
    hits=lib.solve(data,len(data),I(*(o for o,l in holes)),I(*(l for o,l in holes)),I(*counts),
                   b''.join(x for row in lists for x in row),crc,sha,out,ts)
    if hits<0: raise ArithmeticError('CRC recomputation failed')
    file=None
    if out[0]>=0:
        file=bytearray(data)
        for (o,l),rows,i in zip(holes,lists,out): file[o:o+l]=rows[i]
        file=bytes(file)
        if zlib.crc32(file)!=crc or hashlib.sha256(file).digest()!=sha:
            raise ArithmeticError('invalid reconstruction')
    return file,dict(k=counts,space=math.prod(counts),pairs=counts[0]*counts[1]+counts[2]*counts[3],
                     crc_hits=hits,sha_checks=hits,indices=list(out),deltas_ms=ts[0],build_ms=ts[1]-ts[0],
                     lookup_sha_ms=ts[2]-ts[1],native_ms=ts[2],trace_ms=ts[3:],
                     wrapper_ms=1000*(perf_counter()-t))

if __name__=='__main__':
    import random, json
    rng=random.Random(45876)
    results=[]
    holes=[(100+16000*i,16) for i in range(4)]
    for j in range(12):
        data=rng.randbytes(65536)
        zero=bytearray(data)
        pools=[]
        for o,l in holes:
            zero[o:o+l]=bytes(l)
            rows=[rng.randbytes(l) for _ in range(255)]
            rows.insert(rng.randrange(256),data[o:o+l])
            pools.append(rows)
        for missing in (False,True):
            if missing: pools[0][stats['indices'][0]]=rng.randbytes(16)
            f,stats=repair(bytes(zero),holes,pools,zlib.crc32(data),hashlib.sha256(data).digest())
            assert f==(None if missing else data)
            results.append(dict(missing=missing,**stats))
    print(json.dumps(results,indent=2))
