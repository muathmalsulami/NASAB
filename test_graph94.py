import unittest
from graph94 import Graph94,torch
from replay87 import purchase87,np
class Blind94(unittest.TestCase):
    def test_unpaid(self):
        torch.manual_seed(90)
        model=Graph94().eval()
        x=torch.randn(3,15,82)
        e=torch.randn(3,4,224)
        m=torch.tensor([[False]*4,[True,False,False,False],[True,False,True,False]])
        p=torch.randn(3)
        with torch.no_grad():
            a,r=model(x,e,m,p)
            i,j=model.ix.T
            e[~m]=float('nan')
            x[:,1:5][~m]=float('nan')
            x[:,5:9][~m]=float('nan')
            x[:,9:][~(m[:,i]&m[:,j])]=float('nan')
            b,t=model(x,e,m,p)
            torch.testing.assert_close(a,b)
            torch.testing.assert_close(r[m],t[m])
            self.assertEqual(a[0],0)
    def test_sizes(self):
        m=np.ones((1,4,3))
        fees=np.array([5000])
        info=fees,np.ones(1,bool),np.full((1,4),4000),np.array([5000]),np.array([61000]),61000
        x=np.zeros((1,2,24,11))
        sizes=np.full((1,2),60000)
        args=(np.array([2.1]),np.ones((1,5,4)),m,info,x,sizes,True,np.array([True]))
        before=purchase87(*args)
        x.fill(1000000)
        for a,b in zip(before,purchase87(*args)):np.testing.assert_array_equal(a,b)
        self.assertEqual(before[0].sum(),1)
        self.assertFalse(before[2].any())
        self.assertEqual(before[3][0],9000)
if __name__=='__main__':unittest.main()
