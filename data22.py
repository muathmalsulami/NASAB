"""Isolated labelled panels. Only the broker sees history and identities."""
from fetch09 import Path,load,save,sha,sys
from model17 import owner
R=Path('results')
def collect(root,final=True):
    seen=set();owners=set();audit=[]
    for v in (18,19,20,21,22):
        if v==22:
            if not final:break
            for name in ['prior17','fresh17','fresh18','fresh19','fresh20','fresh21']:
                for r in load(R/(name+'.json')):
                    seen.update(r['digests']);owners.add(owner(r))
        names=sorted({r['repo'] for r in load(R/f'fresh{v}.json')} if v<22 else load('set22.json'))
        rows=[]
        for name in names:
            part=load(root/sha(name.encode())[:16]/'steps22.json')
            reason='accepted'
            if not part:reason='no quartet'
            elif owner(part[0]) in owners:reason='owner'
            elif any(seen.intersection(r['digests']) for r in part):reason='primary overlap'
            else:
                owners.add(owner(part[0]))
                rows+=part
                for r in part:seen.update(r['digests'])
            audit.append(dict(v=v,repo=name,n=len(part),reason=reason))
        print(v,len(set(map(owner,rows))),len(rows),sum(bool(r['context']) for r in rows))
        save(R/f'steps{v}_22.json',rows)
    save(R/'inventory22.json',audit)

def parts(final=False):
    a,b,t,d=[load(R/f'steps{v}_22.json') for v in range(18,22)]
    z=load(R/'steps22_22.json') if final else d
    names=sorted(set(map(owner,z)),key=lambda o:sha(('22/'+o).encode()))
    cal=set(names[::4])
    groups=[a+b,t,[r for r in z if owner(r) in cal],[r for r in z if owner(r) not in cal]]
    owners=set();blobs=set()
    for part in groups+([d] if final else []):
        ns=set(map(owner,part));hs={h for r in part for h in r['digests']}
        assert not ns&owners and not hs&blobs
        owners.update(ns);blobs.update(hs)
    return groups
if __name__=='__main__':collect(Path(sys.argv[1]))


