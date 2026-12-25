"""Normalized latent Markov model of two jointly edited code fingerprints."""
from collections import Counter
from functools import lru_cache
from itertools import permutations
import hashlib
import numpy as np
from scipy.special import logsumexp,softmax,xlogy,xlog1py

WIDTH=4096
RATES=np.array([0.,.25,1,2,4,8,16,32,64,128,256,512,1024,2048])/WIDTH
ORDERS=np.array(list(permutations(range(4))))
@lru_cache(maxsize=512)
def sketch(b):
    # Toggling one occurrence of a line flips one bit, including repeated lines.
    counts=Counter()
    z=0
    for item in b.splitlines(keepends=True):
        counts[item]+=1
        digest=hashlib.blake2s(counts[item].to_bytes(4,'big')+item,digest_size=4).digest()
        z ^= 1 << (int.from_bytes(digest,'big')%WIDTH)
    return z

def distances(versions):
    if len(versions)!=5 or any(len(z)!=2 for z in versions):raise ValueError('two paths per snapshot')
    states=[[sketch(b) for b in row] for row in versions]
    return [[[(a^b).bit_count() for a,b in zip(x,y)] for y in states] for x in states]

def log_bit(d,rates,width=WIDTH):
    return xlogy(d,rates)+xlog1py(width-d,-rates)

def transition_table(step,direct,rates=RATES,width=WIDTH):
    # Conditional independence given the two mutation rates. For two ticks
    # we analytically sum the entire unobserved intermediate bit vector.
    b=log_bit(np.arange(width+1)[:,None],rates,width)
    first=lambda weights:np.log(np.maximum(weights,1e-300))
    mix=np.einsum('ij,kl->ikjl',step,direct).reshape(len(rates)**2,-1)
    flip=(rates[:,None]+rates[None,:]-2*np.outer(rates,rates)).ravel()
    return (b,first(step),first(direct),flip,first(mix))

def log_edges(d,b,logw):
    return logsumexp(b[d[:,0],:,None]+b[d[:,1],None,:]+logw,axis=(1,2))

def estimate(observations,weights,allow_zero):
    # EM for the distribution of joint edit intensities. Symmetric path prior.
    obs=np.asarray(observations)
    v=log_bit(obs[:,:,None],RATES)
    ll=(v[:,0,:,None]+v[:,1,None,:]).reshape(len(obs),-1)
    mask=np.ones((len(RATES),len(RATES)),bool)
    if allow_zero:mask[0,0]=False
    else:mask[0,:]=False;mask[:,0]=False
    p=mask/mask.sum()
    for _ in range(24):
        a=softmax(ll+np.log(np.maximum(p.ravel(),1e-300)),axis=1)
        p=(a*np.asarray(weights)[:,None]).sum(axis=0).reshape(mask.shape)
        p=(p+p.T)/2+.05
        p[~mask]=0
        p/=p.sum()
    return p

def learn(train):
    # Direct edits are supervised in training. Approximate the background
    # step distribution from an undirected minimum spanning tree on references.
    direct=[]; past=[]
    for r in train:
        d=np.asarray(r['distances'])
        if r['truth'] is not None:
            direct.append(d[0,1+r['ids'].index(r['truth'])])
        used={1}
        while len(used)<4:
            _,i,j=min((sum(d[i,j]),i,j) for i in used for j in set(range(1,5))-used)
            past.append(d[i,j])
            used.add(j)
    return estimate(past,np.ones(len(past)),True),estimate(direct,np.ones(len(direct)),False)

def logs(ds,params,width=WIDTH,rates=RATES):
    # Output is the four present log likelihoods plus the four paths to absence.
    D=np.asarray(ds,dtype=int)
    if D.ndim!=4 or D.shape[1:]!=(5,5,2) or D.min()<0 or D.max()>width:raise ValueError('distance shape')
    b,step,direct,flip,mix=transition_table(*params,rates,width)
    unique,inv=np.unique(D.reshape(-1,2),axis=0,return_inverse=True)
    tree=log_edges(unique,b,step)[inv].reshape(len(D),5,5)
    observed,inv=np.unique(D[:,0,1:].reshape(-1,2),axis=0,return_inverse=True)
    one=log_edges(observed,b,direct)[inv].reshape(len(D),4)
    # Rescale likelihood vectors before the positive matrix product.
    z=log_bit(observed[:,:,None],flip,width)
    scale=z.max(axis=2)
    v=np.exp(z-scale[:,:,None])
    two=np.log(np.maximum(1e-300,((v[:,0]@np.exp(mix))*v[:,1]).sum(axis=1)))+scale.sum(axis=1)
    two=two[inv].reshape(len(D),4)
    edges=sum(tree[:,1+ORDERS[:,i],1+ORDERS[:,i+1]] for i in range(3))
    ending=np.column_stack([logsumexp(edges[:,ORDERS[:,-1]==i],axis=1) for i in range(4)])
    ending-=logsumexp(ending,axis=1,keepdims=True)
    return ending,one,two

def posterior(components,temperature=1.,prior=.5):
    end,one,two=components
    if temperature<=0 or not 0<prior<1:raise ValueError('invalid prior or temperature')
    logbase=end/temperature-logsumexp(end/temperature,axis=1,keepdims=True)
    single=logbase+one/temperature+np.log1p(-prior)
    hidden=logsumexp(logbase+two/temperature,axis=1)+np.log(prior)
    return softmax(np.column_stack((single,hidden)),axis=1)

def generate(state,weights,rng,width=WIDTH):
    idx=rng.choice(weights.size,p=weights.ravel())
    rates=RATES[list(np.unravel_index(idx,weights.shape))]
    return [int(x)^int.from_bytes(np.packbits(rng.random(width)<p,bitorder='little').tobytes(),'little')
            for x,p in zip(state,rates)]
