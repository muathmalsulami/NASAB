import unittest
from contrast84 import *
class Consistency(unittest.TestCase):
    def test_blind(self):
        net=Contrast84().eval()
        torch.manual_seed(92)
        x=torch.randn(4,2,12,199)
        x[...,0]=1
        h=torch.randn(4,6,203)
        z=torch.randn(4,10,95)
        with torch.no_grad():
            s=net(x,h,z)[0]
            x[...,1]=999
            torch.testing.assert_close(net(x.flip(1),h,z)[0],s)
            torch.testing.assert_close(net(x[1:2],h[1:2],z[1:2])[0],s[1:2])
    def test_pairs(self):
        y,nxt=pairs84()
        self.assertEqual(194732,len(y))
        self.assertFalse(y[::2].any())
        self.assertTrue(y[1::2].any(1).all())
        torch.testing.assert_close(nxt.flatten().sort().values,torch.arange(y.numel(),device='cuda'))
        torch.testing.assert_close(y.flatten()[nxt],y)
if __name__=='__main__':unittest.main()
