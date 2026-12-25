from message82 import *
import unittest
from repair82 import limited
class BudgetTest(unittest.TestCase):
    def test_bound(self):
        x=np.ones((3,2,227),np.float32)
        x[:,:,0]=53248
        x[:,:,12:14]=np.log1p([[24575,1],[24576,1],[1,24577]])[:,None,:]
        y,b=limited(x)
        np.testing.assert_array_equal(b[:,0],[False,False,True])
        np.testing.assert_array_equal(y[:2],x[:2])
        self.assertFalse(y[2,:,2:].any())
        np.testing.assert_array_equal(y[:,:,0],x[:,:,0])
    def test_ablation(self):
        torch.manual_seed(82)
        m=Messages82().eval()
        x=torch.randn(6,16,157)
        z=torch.randn(6,4,8,69)
        link=torch.randint(0,4,(6,4,8,16,9))
        r=torch.randn(6,4,224)
        p=torch.randn(6)
        use=torch.rand(6,4)>.5
        a=m(p,x,z,link,r,use)[0]
        x[:,:,1]=12
        z[~use]=20
        link[~use]=0
        r[~use]=3
        b=m(p,x,z,link,r,use)[0]
        torch.testing.assert_close(a,b)
        self.assertFalse(a[~use].any())
    def test_cost(self):
        data=support(VALID)
        allowed=np.concatenate([np.load(R/f'allowed82_{t}.npy') for t in VALID])
        np.testing.assert_array_equal(data[:,:,2],allowed)
        self.assertFalse(limited(data)[1].any())
if __name__=='__main__':unittest.main()
