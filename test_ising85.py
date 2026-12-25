from ising85 import *
from itertools import product
import unittest
class TestIsing(unittest.TestCase):
    def test_enumeration(self):
        torch.manual_seed(3)
        m=Partition85(3).double()
        bias=torch.randn(9,6,dtype=torch.double,requires_grad=True)
        w=torch.randn(9,15,dtype=torch.double,requires_grad=True)
        valid=(torch.rand(9,6)>.45).double()
        valid[:,0]=1
        _,z=m.partition(bias,w,valid)
        ref=[]
        for b,c,mask in zip(bias,w,valid):
            s=[]
            for signs in product([0.,1.],repeat=6):
                if not any(signs) or any(t and not k for t,k in zip(signs,mask)):continue
                energy=sum(b[i]*signs[i] for i in range(6))
                for a,(i,j) in enumerate(m.endpoints.T):
                    if signs[i]!=signs[j] and mask[i] and mask[j]:energy=energy-c[a]
                s.append(energy)
            ref.append(torch.stack(s).logsumexp(0)-np.log(len(s)))
        target=torch.stack(ref)
        torch.testing.assert_close(z,target)
        torch.testing.assert_close(torch.autograd.grad(z.sum(),[bias,w]),torch.autograd.grad(target.sum(),[bias,w]))
    def test_mask(self):
        x=torch.randn(3,2,12,199)
        x[...,0]=(torch.rand(3,2,12)>.5).float()
        x[:,:,0,0]=1.
        m=Partition85().eval()
        prior=torch.ones(3)
        a=m(x,prior)[0]
        x[...,1]=5.
        x[...,2:][x[...,0]==0]=10.
        torch.testing.assert_close(a,m(x.flip(1),prior)[0])
if __name__=='__main__':unittest.main()
