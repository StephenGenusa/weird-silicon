# SPDX-License-Identifier: MIT
import math,sys,json,zlib,statistics,subprocess,hashlib,zipfile
from pathlib import Path
from engine import dictionary
from core import repair
root=Path(sys.argv[1])
def sha(x): return hashlib.sha256(x).hexdigest()
def median(rows,k): return statistics.median(x[k] for x in rows)
def check(run):
    d=root/run
    rows=[json.loads(line) for line in (d/'results.jsonl').read_text().splitlines()]
    assert len(rows)==14 and len(set(x['name'] for x in rows))==14
    for x in rows:
        name=x['name']
        gold=(root/'gold'/name).read_bytes()
        trace=json.loads((d/'trace'/(name+'.json')).read_text())
        holes=x['holes']
        base=[[a.encode('latin1') for a in row] for row in trace['baseline']]
        pools=[[a[0].encode() for a in events['best']] for events in trace['fim']]
        assert sha(gold)==x['sha'] and '%08x'%zlib.crc32(gold)==x['crc']
        data=bytearray(gold)
        answers=[]
        for o,l in holes:
            answers.append(data[o:o+l])
            data[o:o+l]=bytes(l)
        full=dictionary(bytes(data),holes,k=10**8)
        x['uncapped_dictionary_sizes']=list(map(len,full))
        x['uncapped_dictionary_coverage']=[a in pool for a,pool in zip(answers,full)]
        x['ranks']=[p.index(a)+1 if a in p else None for p,a in zip(pools,answers)]
        x['baseline']['ranks']=[p.index(a)+1 if a in p else None for p,a in zip(base,answers)]
        for stats,candidates,won in [(x,pools,x['recovered']),(x['baseline'],base,x['baseline']['success'])]:
            assert won==all(stats['ranks'])
            result,_=repair(bytes(data),holes,candidates,zlib.crc32(gold),bytes.fromhex(x['sha']))
            assert result==(gold if won else None)
        orig=root/'gold'/x['input']
        saved=d/x['input']
        assert saved.exists()==x['recovered']
        if saved.exists():
            assert subprocess.run(['cmp',orig,saved]).returncode==0
            sums=subprocess.check_output(['sha256sum',orig,saved]).decode().splitlines()
            assert sums[0].split()[0]==sums[1].split()[0]
            x.update(cmp_exit=0,diff_bytes=0,output_sha256=sums[1].split()[0],original_sha256=sums[0].split()[0])
            if 'member' in x:
                with zipfile.ZipFile(saved) as z:
                    assert z.testzip() is None and z.read(x['member'])==gold
                    x['record']=z.read(next(i for i in z.namelist() if i.endswith('/RECORD'))).decode()
        print(run,name,x['ranks'],x['baseline']['ranks'],all(x['uncapped_dictionary_coverage']))
    stats=dict(files=len(rows),bit_exact=sum(x['recovered'] for x in rows),
        baseline_exact=sum(x['baseline']['success'] for x in rows),
        uncapped_dictionary_possible=sum(all(x['uncapped_dictionary_coverage']) for x in rows),
        holes=sum(sum(bool(r) for r in x['ranks']) for x in rows),
        top1_files=sum(x['ranks']==[1]*4 for x in rows),
        baseline_holes=sum(sum(bool(r) for r in x['baseline']['ranks']) for x in rows),
        bytes=sum(x['bytes'] for x in rows),crc_hits=sum(x['crc_hits'] for x in rows),
        **{'median_'+k:median(rows,k) for k in ['native_ms','wrapper_ms','fim_s','e2e_s','build_ms','lookup_sha_ms','elapsed_s']})
    print(stats)
    return dict(runtime=json.loads((d/'model.json').read_text()),summary=stats,files=rows)
a=json.loads((root/'synthetic.json').read_text())
assert len(a)==24 and max(i['native_ms'] for i in a)<50
res=dict(synthetic=a,gate=check('gate2'),stress=check('random'),context=json.loads((root/'context.json').read_text()))
(root/'benchmark.json').write_text(json.dumps(res,indent=2))
