"""Exact acceleration when the saved-mask family is a Cartesian product."""
from .review import Planner


class SplitPlanner(Planner):
    def __init__(self,actions,tables,weights=None):
        super().__init__(actions,tables,weights)
        self.drops={}
        for m,d in self.actions:self.drops.setdefault(m,d)
        self.split=None
        # Never split a probability pair. The cardinality test certifies
        # that every combination of projected masks is attainable.
        for i in sorted(range(2,self.n,2),key=lambda j:abs(2*j-self.n)):
            low=(1<<i)-1
            left={m&low for m in self.drops}
            right={m>>i for m in self.drops}
            if len(left)*len(right)==len(self.drops):
                self.split=(i,low,Planner([(x,0) for x in left],self.tables[:i//2],self.weights[:i]),
                            Planner([(x,0) for x in right],self.tables[i//2:],self.weights[i:]))
                break

    def _leaf(self,known,yes):
        if self.split is None:return super()._leaf(known,yes)
        i,low,left,right=self.split
        a,b=(known&low,yes&low),(known>>i,yes>>i)
        u,(l,_)=left.leaf(*a)
        v,(r,_)=right.leaf(*b)
        m=l|(r<<i)
        return u*right.stats(*b)[0]+v*left.stats(*a)[0],(m,self.drops[m])
