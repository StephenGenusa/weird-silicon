# SPDX-License-Identifier: MIT
"""Generate candidate pools solely from damaged source and hole coordinates."""
import re, time, collections, itertools, os
from core import repair

def dictionary(data,holes,k=256):
    # Local copy + token bigrams, builtins and simple composed expressions.
    chunks=data.split(b'\0')
    words=collections.Counter(re.findall(rb'[A-Za-z_]\w*|\d+',data))
    names=list(dict.fromkeys([x for x,_ in words.most_common(80)]+[b'0',b'1',b'2',b'i']))
    def candidates():
        for x in names: yield x
        for t in chunks:
            for m in re.finditer(rb'\w+|[^\s\w]',t):
                for l in lengths: yield t[m.start():m.start()+l]
        for x in names:
            for f in b'len min max sum sorted abs str list int float range enumerate'.split()+names:
                yield f+b'('+x+b')'
            yield b'return '+x
        for x,y in itertools.product(names,repeat=2):
            yield x+b'['+y+b']'
            for op in b'+ - / * == < > != // % . = += >= <='.split():
                yield x+b' '+op+b' '+y
                yield x+op+y
    lengths=sorted(set(l for _,l in holes))
    seen={l:{} for l in lengths}
    for x in candidates():
        if len(x) in seen and len(seen[len(x)])<k: seen[len(x)][x]=None
    return [list(seen[l]) for o,l in holes]

class FIM:
    def __init__(self):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA GPU required for FIM beam search')
        from transformers import AutoModelForCausalLM,AutoTokenizer
        self.torch=torch
        self.model_id='Qwen/Qwen2.5-Coder-1.5B'
        kw=dict(local_files_only=(os.environ.get('LAZARUS_LOCAL_ONLY')=='1'),revision='df3ce67c0e24480f20468b6ef2894622d69eb73b')
        self.tok=AutoTokenizer.from_pretrained(self.model_id,**kw)
        self.model=AutoModelForCausalLM.from_pretrained(self.model_id,dtype=torch.bfloat16,**kw).eval().to('cuda')
        # Single-line printable ASCII regime. BPE's space marker maps to space.
        self.bytes=[None]*self.model.config.vocab_size
        for token,i in self.tok.get_vocab().items():
            x=token.replace('Ġ',' ')
            if i<151643 and x.isascii() and x.isprintable(): self.bytes[i]=x.encode()
        self.sizes=torch.tensor([len(x) if x else 10000 for x in self.bytes],device='cuda',dtype=torch.int32)
        torch.cuda.synchronize()

    def beam(self,data,hole,k=256,width=256):
        torch=self.torch
        o,l=hole
        if l>24: raise ValueError('max hole 24 bytes')
        def mask(chunk): return re.sub(b'\x00+',b'...',chunk).decode('utf8','ignore')
        prefix=self.tok.encode(mask(data[:o]),add_special_tokens=False)[-384:]
        suffix=self.tok.encode(mask(data[o+l:]),add_special_tokens=False)[:384]
        ids=[151659]+prefix+[151661]+suffix+[151660]
        x=torch.tensor([ids],device='cuda')
        remain=torch.tensor([[l]],device='cuda',dtype=torch.int32)
        score=torch.zeros((1,1),device='cuda')
        beam=[b'']
        found={}
        kv=None
        events=[]
        t=time.perf_counter()
        with torch.inference_mode():
            for step in range(l):
                output=self.model(input_ids=x,past_key_values=kv,use_cache=True,logits_to_keep=1)
                kv=output.past_key_values
                scores=output.logits[:,0,:].float().log_softmax(-1).add_(score)
                scores.masked_fill_(self.sizes[None,:]>remain,-torch.inf)
                val,idx=scores.flatten().topk(8192)
                values=val.tolist()
                choices=idx.tolist()
                active=[]; parents=[]; tokens=[]; probs=[]
                for prob,choice in zip(values,choices):
                    if prob==float('-inf'): break
                    parent,token=divmod(choice,len(self.bytes))
                    piece=beam[parent]+self.bytes[token]
                    if len(piece)==l:
                        if prob>found.get(piece,(-1e30,))[0]: found[piece]=(prob,step+1)
                    elif len(active)<width:
                        parents.append(parent); tokens.append(token); probs.append(prob); active.append(piece)
                events.append(dict(step=step+1,unique=len(found),ms=1000*(time.perf_counter()-t)))
                if not active or (len(found)>=k and sorted(found.values(),reverse=True)[k-1][0]>=probs[0]): break
                kv.reorder_cache(torch.tensor(parents,device='cuda'))
                x=torch.tensor(tokens,device='cuda')[:,None]
                score=torch.tensor(probs,device='cuda')[:,None]
                remain=torch.tensor([l-len(a) for a in active],device='cuda',dtype=torch.int32)[:,None]
                beam=active
        best=sorted(found,key=found.get,reverse=True)[:k]
        return best,dict(events=events,best=[(x.decode(),*found[x]) for x in best])
