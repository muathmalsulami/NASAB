"""Read an offline planning problem, print one recommendation, perform no action."""
import sys,json
from .review import compile_actions
from .fast_review import SplitPlanner

def suggest(obj):
    acts=compile_actions(obj['carriers'],obj['blocks'])
    p=SplitPlanner(acts,obj['tables'],obj.get('weights'))
    answers={}
    for key,v in obj.get('answers',{}).items():
        if str(int(key))!=key:raise ValueError('canonical integer IDs required')
        answers[int(key)]=v
    decision=p.recommend(answers,obj['remaining'])
    for k,d in list(decision.items()):
        if k.startswith('drop_'):decision[k]=[i for i in range(d.bit_length()) if d>>i&1]
    return decision

if __name__=='__main__':
    print(json.dumps(suggest(json.load(sys.stdin)),indent=2))
