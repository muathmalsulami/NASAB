from all79 import *
class Ordinal80(All77):
    def __init__(self):
        super().__init__()
        self.mlp[-1]=nn.Linear(32,4)
    def forward(self,z):
        u=self.encoder(z)
        mean=u[:,4:].mean(1,keepdim=True).expand_as(u)
        mx=u[:,4:].amax(1,keepdim=True).expand_as(u)
        duration=self.time(torch.cat([u,mean,mx],2))
        energies=self.mlp(torch.cat([u,duration],2)[:,self.perms].flatten(2))
        alt=energies.view(len(z),4,6,4).logsumexp(2)
        visible=alt[:,:,0]
        absent=alt[:,:,1:].logsumexp(1)
        score=visible[:,0]-torch.cat([visible[:,1:],absent],1).logsumexp(1)
        return score,energies,duration,torch.cat([visible,absent],1)
def pre80():
    chunks=[]
    for i in range(34):
        with np.load(R/f'full80_{i:03d}.npz') as data:chunks.append((data['x'],data['tm']))
    x,d=map(np.concatenate,zip(*chunks))
    del chunks
    assert len(x)==151132 and d.shape==(len(x),10)
    f=np.load(R/'norm76.npz')
    g=np.load(R/'norm78.npz')
    norm=(f['mean'],f['std']),(g['mean'],g['std'])
    mu=np.r_[f['mean'],g['mean']];sigma=np.r_[f['std'],g['std']]
    return torch.as_tensor(((x.astype('f')-mu)/sigma).clip(-5,5),device='cuda'),torch.as_tensor(np.digitize(d,[2,4,9]),device='cuda'),norm
def run80():
    x,gaps,norm=pre80()
    v,_=load78(VALID,norm)
    t,_=load78(TRAIN,norm)
    truth=torch.as_tensor(panel(TRAIN)[2],device='cuda',dtype=torch.float32)
    y,d=panel(VALID)[2:4]
    base=prior77()
    active=np.load(R/'cold64.npy')>=-2
    pred=[]
    for seed in range(4):
        torch.manual_seed(seed+800)
        net=Ordinal80().cuda()
        w=torch.load(R/f'all79_{seed}_13.pt',weights_only=True)
        with torch.no_grad():
            for key in ('mlp.5.weight','mlp.5.bias'):
                w[key]=w[key][[0,1,1,1]].clone()
            w['mlp.5.bias'][1:]-=np.log(3.)
        net.load_state_dict(w)
        opt=torch.optim.AdamW(net.parameters(),lr=.0012)
        runs=[]
        for epoch in range(16):
            if epoch==10:opt=torch.optim.AdamW(net.parameters(),lr=.0003)
            net.train()
            for j in torch.randperm(len(x) if epoch<10 else len(t),device='cuda').split(640):
                if epoch<10:
                    s,a,b,c=net(x[j])
                    target=torch.where(j%4==0,0,3+j%4)
                    loss=F.cross_entropy(c,target)+.35*F.cross_entropy(b.flatten(0,1),gaps[j].flatten())+.2*F.cross_entropy(a.flatten(1),j%4)
                else:
                    s,*_=net(t[j])
                    loss=F.binary_cross_entropy_with_logits(s,truth[j])
                opt.zero_grad();loss.backward();opt.step()
            if epoch in (5,9,11,15):
                net.eval()
                with torch.no_grad():
                    runs.append(torch.cat([net(u)[0] for u in v.split(512)]).cpu().numpy())
                torch.save(net.state_dict(),R/f'ordinal80_{seed}_{epoch}.pt')
        pred.append(runs)
        np.savez_compressed(R/'dev80.npz',scores=pred)
        z=np.mean(pred,0)
        print(seed,[metric(y,d,base+.2*active*s) for s in (z[1],z[-1])],metric(y,d,z[-1]),flush=True)
if __name__=='__main__':run80()

