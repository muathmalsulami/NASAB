from temporal76 import *
import unittest
from itertools import permutations
class TestTemporal(unittest.TestCase):
    def test_counts(self):
        z=chronology76(np.array([[1,4,2,7,3]]))
        np.testing.assert_array_equal(z[:,PATHS[0]],[[1,4,2,7],[5,2,7,3]])
    def test_invariance(self):
        torch.manual_seed(76)
        net=Temporal76(95).eval()
        net.patch[-1].reset_parameters()
        x=torch.randn(5,2,12,199)
        x[...,0]=1
        h=torch.randn(5,6,203)
        z=torch.randn(5,10,95)
        with torch.no_grad():
            y,_,pred=net(x,h,z)
            x[...,1]=999
            for tail in permutations((2,3,4)):
                order=(0,1,*tail)
                perm=[EDGES.index(tuple(sorted([order[i],order[j]]))) for i,j in EDGES]
                ix=[PATHS.tolist().index([perm[j] for j in v]) for v in PATHS]
                s,_,u=net(x.flip(1),h[:,ix],z[:,perm])
                torch.testing.assert_close(s,y)
                torch.testing.assert_close(u,pred[:,perm])
if __name__=='__main__':unittest.main()
