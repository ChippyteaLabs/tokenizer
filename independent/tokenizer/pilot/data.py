"""No source, teacher, test bank or production checkpoint inputs."""
import hashlib
import itertools
import random
import time
from collections import Counter

from ..fast.runtime import Tokenizer
from ..lab import Codec
from ..lab.check import spans

COLOURS = "red blue green black white brown silver gold".split()
NOUNS = "moon sun sky sea air fire hill tree".split()
FAMILIES = ("record","change","order")
END=2
BOS=1


def family_rows(seed, n, family, seen, wording, training):
    """Allocate a fact set once even if the name/value rows are reversed."""
    rng=random.Random(seed)
    accepted=0
    while accepted<n:
        a,b = rng.sample(COLOURS,2)
        c,d = rng.sample(NOUNS,2)
        names=[f"{a} {c}",f"{b} {d}"]
        m,k=rng.sample(range(1,10),2)
        signs=rng.choices("+-",k=2)
        values=[signs[0]+str(m),signs[1]+str(k)]
        reverse=rng.randrange(2)
        if family=="change":
            names=["dawn","noon"]
            key=(family,a,c,*values)
        elif family=="order":
            names=[a+" "+b,b+" "+a]
            key=(family,*sorted(zip(names,values)))
        else:
            key=(family,*sorted(zip(names,values)))
        if key in seen:
            continue
        seen.add(key)
        layout=2 if wording else rng.randrange(2)
        facts=[]
        for name,value in zip(names,values):
            if family=="change":
                verb="gained" if value[0]=="+" else "lost"
                facts.append([f"At {name} the {a} {c} {verb} {value[1]} boxes.",
                              f"The {a} {c} {verb} {value[1]} boxes at {name}.",
                              f"At {name}, {value[1]} boxes were {verb} by the {a} {c}."][layout])
            else:
                facts.append([f"Entry {name} records {value} units.",
                              f"Row {name} has {value} units.",
                              f"The value for {name} is {value} units."][layout])
        if reverse: facts.reverse()
        body=" ".join(facts)
        if training and accepted%4==0:
            body=["Read this carefully. ", "Use only the facts below. ", "Read the following two lines. "][accepted//4%3]+body
        for name,value in zip(names,values):
            if family=="change":
                query=[f"Give the change at {name}.",f"Read the change at {name}.",f"What was the change at {name}?"][layout]
            else:
                query=[f"Read entry {name}.",f"Give row {name}.",f"Which value belongs to {name}?"][layout]
            yield (body+"\n"+query+"\n",value,family)
        accepted+=1


def corpus():
    seen=set()
    output={}
    for j,(split,n) in enumerate([("train",1600),("facts",192),("wording",192)]):
        output[split]=list(itertools.chain.from_iterable(
            family_rows(711+10*j+i,n,family,seen,split=="wording",split=="train")
            for i,family in enumerate(FAMILIES)))
    all_prompts=[p for rows in output.values() for p,_,_ in rows]
    assert len(set(all_prompts))==len(all_prompts)
    return output


def windows(ids):
    history=[(0,BOS)]
    prev=BOS
    for parts in spans(ids):
        for token in parts:
            row=(prev,token)
            prev=token
        history.append(row)
    return history+[(prev,BOS)]


def prepare():
    plain=Codec()
    codec=Tokenizer(mode=1,workers=32)
    result={}
    for split,rows in corpus().items():
        prompts=[s for s,_,_ in rows]
        start=time.perf_counter()
        packed=codec.batch(prompts,packed=True)
        elapsed=time.perf_counter()-start
        resolve_start=time.perf_counter()
        encoded=[]
        digest=hashlib.sha256()
        for (prompt,answer,family),raw in zip(rows,packed):
            ids=memoryview(raw).cast("H")
            base=plain.encode(prompt)
            target=plain.encode(answer)
            assert len(target)==2 and plain.decode(target)==answer
            assert codec.decode(ids)==prompt
            assert [i for group in spans(ids) for i in group]==base
            assert all(3<=i<55296 for i in base+target)
            digest.update(prompt.encode()+b"\0"+raw+b"\0"+answer.encode()+b"\0")
            encoded.append((windows(base),windows(ids),target+[END],family))
        lengths=[sorted({len(row[arm]) for row in encoded}) for arm in (0,1)]
        if split=="train":
            coverage=lengths
        elif not all(set(test)<=set(train) for test,train in zip(lengths,coverage)):
            raise ValueError(f"unseen lengths in {split}: {lengths} vs {coverage}")
        result[split]=(encoded,{"rows":len(rows),"families":dict(Counter(a[2] for a in rows)),
                                "sha256":digest.hexdigest(),"packed_seconds":elapsed,
                                "verify_resolve_and_literal_seconds":time.perf_counter()-resolve_start,
                                "lengths":lengths,
                                "with_references":sum(len(x[0])>len(x[1]) for x in encoded),
                                "literal":sum(len(x[0])-2 for x in encoded),
                                "pairs":sum(len(x[1])-2 for x in encoded),
                                "max_prompt":max(len(x[0]) for x in encoded)})
    return result


if __name__=="__main__":
    for name,(_,stats) in prepare().items():print(name,stats)
