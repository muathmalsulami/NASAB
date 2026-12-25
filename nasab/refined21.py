"""Joint selection and a shared logit correction for common-mode errors."""
from nasab.router21 import visible, StandardScaler, np, expit, minimize, loss_grad

def objective(theta,x,z,g,s,y,r):
    w,b=theta[:x.shape[1]],theta[x.shape[1]:]
    a=expit(x@w)
    v=g+a*(s-g)+z@b
    e=expit(v)-y
    grad=np.r_[x.T@(e*(s-g)*a*(1-a)),z.T@e]/len(x)
    return np.mean(np.logaddexp(0,v)-y*v)+.5*r*(theta@theta),grad+r*theta

def refined(rows,g,s,y):
    k=len(y)
    raw=np.stack([visible(r) for r in rows])
    z=np.c_[raw,g,s,s-g,abs(s-g)]
    h=np.clip(StandardScaler().fit(z[:k]).transform(z),-4,4)
    # Context-only gate avoids using the query's minimum distance as a routing cue.
    ctx=np.c_[np.ones(len(z)),h[:,[0,1,2,7,8,13,14]]]
    full=np.c_[np.ones(len(z)),h]
    base=np.c_[np.ones(len(z)),h[:,-4:-2]]
    empty=np.zeros((len(g),0))
    out={};weights={}
    for name,x,f in [('fixed',full[:,:1],empty),('blindgap',ctx,empty),('adaptive',full,empty),
                     ('affine_fixed',full[:,:1],base),('affine',full,base),('offset',ctx,full[:,:-4]),('residual',full,full),
                     ('offset_fixed',full[:,:1],full[:,:-4])]:
        for r in [.01,.08]:
            key=name+str(r)
            fit=minimize(objective,np.zeros(x.shape[1]+f.shape[1]),jac=True,method='L-BFGS-B',
                         args=(x[:k],f[:k],g[:k],s[:k],y,r),options={'gtol':1e-8})
            if not fit.success:raise RuntimeError(fit.message)
            a=expit(x@fit.x[:x.shape[1]])
            out[key]=(g+a*(s-g)+f@fit.x[x.shape[1]:])[k:]
            weights[key]=a[k:]
    return out,weights
