from edges41 import *
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
def neighbors():
    index={e:k for k,e in enumerate(EDGES)}
    def get(a,b):return index[tuple(sorted((a,b)))]
    return torch.tensor([[[get(a,k),get(b,k)] for k in range(5) if k not in (a,b)] for a,b in EDGES])
ADJ=neighbors()
def vectors41(tags):
    data=[]
    for t in tags:
        with np.load(R/f'graphs41_{t}.npz') as saved:
            if t not in TRAIN:assert np.all(saved['aux']==-1)
            data.append(tuple(saved[n] for n in ('x','y','d','trees','raw','aux')))
    x,y,d,trees,raw,gap=map(np.concatenate,zip(*data))
    types=trees[:,:60].reshape(-1,10,6)
    gram=trees[:,60:].reshape(-1,10,10)
    adj=ADJ.numpy()
    common=gram[:,np.arange(10)[:,None,None],adj]
    union=1.+types[:,:,0,None,None]+types[:,adj,0]-common
    iou=common/union
    e=np.concatenate([np.log1p(types),raw[:,:,:8]+raw[:,:,8:16],abs(raw[:,:,:8]-raw[:,:,8:16]),raw[:,:,16:]],2)
    joined=np.stack([np.log1p(common).mean(-1),iou.mean(-1),abs(np.diff(iou,axis=-1).squeeze(-1))],-1)
    return x,e,joined,y.astype(float),gap,d
def preprocess(train,test):
    fit=[]
    result=[[],[]]
    for j in range(3):
        x=train[j]
        ax=tuple(range(x.ndim-1))
        mu=x.mean(ax)
        std=x.std(ax).clip(.001)
        fit.append((mu,std))
        for i,data in enumerate((train,test)):
            result[i].append(torch.as_tensor(((data[j]-mu)/std).clip(-4,4),dtype=torch.float32))
    return result,fit

class Triangle(nn.Module):
    def __init__(self,edge,aux,width=24,mode='both'):
        super().__init__()
        self.mode=mode
        self.leg=nn.Sequential(nn.Linear(edge,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.msg=nn.Sequential(nn.Linear(3*width+aux,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.edge=nn.Sequential(nn.Linear(width*3,width),nn.SiLU(),nn.Dropout(.15))
        self.step=nn.Linear(width,4)
        self.local=nn.Linear(width,1)
        self.global_x=nn.Sequential(nn.Dropout(.22),nn.Linear(548,64),nn.SiLU(),nn.Dropout(.35),nn.Linear(64,1))
    def forward(self,x,e,v):
        z=self.leg(e)
        a,b=z[:,ADJ[:,:,0]],z[:,ADJ[:,:,1]]
        m=self.msg(torch.cat([z[:,:,None,:].expand_as(a),a+b,abs(a-b),v],-1))
        g=self.edge(torch.cat([z,m.mean(2),m.amax(2)],-1))
        local=self.local(g[:,0]).flatten()
        global_x=self.global_x(x).flatten()
        s=local+global_x if self.mode=='both' else local if self.mode=='local' else global_x
        return s,self.step(g)
def learn(train,test,mode='both',seed=41,epochs=18,task=.45):
    torch.manual_seed(seed)
    (features,v),fit=preprocess(train,test)
    y=torch.tensor(train[3],dtype=torch.float32)
    gaps=torch.tensor(train[4],dtype=torch.long).clamp(max=4)-1
    assert (gaps>=0).all()
    net=Triangle(features[1].shape[-1],features[2].shape[-1],mode=mode)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.04)
    pred={}
    for epoch in range(1,epochs+1):
        net.train()
        for ix in torch.randperm(len(y)).split(384):
            opt.zero_grad(set_to_none=True)
            score,depth=net(*(a[ix] for a in features))
            loss=F.binary_cross_entropy_with_logits(score,y[ix])+task*F.cross_entropy(depth.flatten(0,1),gaps[ix].flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3)
            opt.step()
        if epoch in (3,6,10,14,epochs):
            net.eval()
            with torch.no_grad():
                pred[epoch]=torch.cat([net(*(f[i:i+512] for f in v))[0] for i in range(0,len(v[0]),512)]).numpy()
    return pred,net,fit
if __name__=='__main__':
    train=vectors41(TRAIN);test=vectors41(VALID)
    for mode in ('both','local','global'):
        p,_,_=learn(train,test,mode)
        for e,s in p.items():print(mode,e,metric(test[3].astype(bool),test[5],s),flush=True)
