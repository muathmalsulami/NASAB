"""Regularize the position of the boundary using uncertainty and a pointwise anchor."""
from model19 import *
def improve(raw,z,y,present,b):
    k=len(b)
    prior=np.ones(z.shape[1])/z.shape[1]
    # Penalize disagreement, aligned with the same candidate in every column.
    mean=z@prior
    deviations=z-mean[:,None]
    spread=np.column_stack([z.std(axis=1),np.min(deviations,axis=1),np.max(deviations,axis=1)])
    scale=StandardScaler().fit(spread[:k])
    aug=np.column_stack([z,np.clip(scale.transform(spread),-4,4)])
    init=np.r_[prior,np.zeros(3)]
    def fit(tau,ridge,anchor,lo=.2,hi=.5):
        x=aug[:k]
        def loss(beta):
            v,g=smooth(x@beta,y,present,tau,lo,hi)
            # Proper scoring rule term with a fixed scale, plus ridge on deviation from uniform.
            s=2*x@beta
            q=beta-init
            point=np.mean(np.logaddexp(0,s)-s*y)
            return v+anchor*point+ridge*(q@q)/2,x.T@(g+2*anchor*(expit(s)-y)/k)+ridge*q
        result=minimize(loss,init,jac=True,method='L-BFGS-B')
        if not result.success:raise ArithmeticError(result.message)
        return aug@result.x
    raw['uncertainty19']=fit(.35,.4,0)
    raw['anchored19']=fit(.35,.4,.25)
    raw['wide19']=fit(.35,.4,.25,.05,.8)
    raw['center19']=fit(.35,.4,.25,.34,.36)
    raw['guard19']=.5*(raw['anchored19']+mean)
    # Matched ablation with the band term removed.
    def point(beta):
        s=2*aug[:k]@beta;q=beta-init
        return .25*np.mean(np.logaddexp(0,s)-s*y)+.2*(q@q),aug[:k].T@(.5*(expit(s)-y)/k)+.4*q
    raw['point_aug19']=aug@minimize(point,init,jac=True,method='L-BFGS-B').x
    raw['guard_point19']=.5*(raw['point_aug19']+mean)
if __name__=='__main__':dev(True)
