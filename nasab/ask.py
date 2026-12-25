"""Score a small review panel from JSON stdin. Never write to the reviewed inputs."""
import json,sys
from .lineage import Lineage

def unique(pairs):
    result={}
    for k,v in pairs:
        if k in result:raise ValueError('duplicate key')
        result[k]=v
    return result

def recommend(obj):
    answers=obj.get('answers',{})
    if not isinstance(answers,dict) or any(not k.isascii() or not k.isdigit() or str(int(k))!=k for k in answers):
        raise ValueError('canonical nonnegative IDs required')
    p=Lineage(obj['probs'],obj['groups'],obj['rho'],obj['quota'])
    return p.suggest({int(k):v for k,v in answers.items()},obj.get('remaining',min(p.n,3)-len(answers)))

if __name__=='__main__':
    print(json.dumps(recommend(json.load(sys.stdin,object_pairs_hook=unique)),indent=2))
