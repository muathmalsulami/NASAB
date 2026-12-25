import unittest
from ordinal80 import *
class Tests(unittest.TestCase):
    def test_joint(self):
        x=torch.randn(7,10,142)
        m=Ordinal80().eval()
        with torch.no_grad():
            s,a,t,c=m(x)
            torch.testing.assert_close(s.sigmoid(),c.softmax(1)[:,0])
            for order in ORD77:
                ix=encode77(order)
                b,_,h,j=m(x[:,ix])
                torch.testing.assert_close(h,t[:,ix])
                rev=[n-1 for n in order]+[4,5,6]
                torch.testing.assert_close(c[:,rev],j)
                torch.testing.assert_close(b.sigmoid(),c.softmax(1)[:,order[0]-1])
    def test_trajectories(self):
        with np.load(R/'full80_000.npz') as archive:a=dict(archive)
        t=a['tm']
        for i,(u,v) in enumerate(EDGES):
            expected=sum(t[:,EDGES.index((j,j+1))] for j in range(u,v))
            np.testing.assert_array_equal(t[:,i],expected)
        np.testing.assert_array_equal(t[1::4,0],t[::4,0]+t[::4,4])
        self.assertTrue(np.all(t[:,0]>=np.arange(len(t))%4+1))
        shared=np.r_[0:69,70:116,120:124,130:142]  # omit window-wide cardinality, absence and rarity
        np.testing.assert_array_equal(a['x'][::4,3][:,shared],a['x'][3::4,0][:,shared])
        self.assertEqual(a['x'].shape[2],142)
    def test_model(self):
        w=torch.load(R/'all79_0_13.pt',weights_only=True)
        for k in ('mlp.5.weight','mlp.5.bias'):w[k]=w[k][[0,1,1,1]].clone()
        net=Ordinal80()
        net.load_state_dict(w)
        s,a,b,c=net(torch.randn(12,10,142))
        j=torch.arange(12)
        target=torch.where(j%4==0,0,3+j%4)
        loss=F.cross_entropy(c,target)+.2*F.cross_entropy(a.flatten(1),j%4)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
if __name__=='__main__':unittest.main()

