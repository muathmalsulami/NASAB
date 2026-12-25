from pilot14 import evidence_rows,split,load,sha,R
def past_rows(name):
    rows=evidence_rows(name)
    for row,v in zip(rows,load(R/(name+'Sketch15.json')),strict=True):
        if v['check']!=sha(str(row['digests']).encode()):raise ValueError('join')
        row['distances']=v['distances']
    return rows
def datasets(test=False):
    a,b,c=split(past_rows('dev'))
    a+=past_rows('hold')
    b+=past_rows('fresh')
    if test:
        fresh=load(R/'fresh15.json')
        seen={h for r in a+b+c for h in r['digests']}
        excludes={r['repo'] for r in fresh if seen.intersection(r['digests'])}
        c=[r for r in fresh if r['repo'] not in excludes]
        print('excluded overlaps',sorted(excludes))
    owners=set()
    blobs=set()
    for group in [a,b,c]:
        org={r['repo'].split('/')[0].lower() for r in group}
        files={h for r in group for h in r['digests']}
        if owners&org or files&blobs:raise ValueError('cross-split overlap')
        owners.update(org)
        blobs.update(files)
    return a,b,c

