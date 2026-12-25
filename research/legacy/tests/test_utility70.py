from policy70 import *
import unittest
class TestChoice(unittest.TestCase):
    def inputs(self):
        score=np.array([1.7,2.1])
        cold=np.ones(2)
        delta=np.zeros((2,11))
        delta[:,1:]=np.arange(10)
        util=np.ones((2,5,4))
        util[:,1,2]=3
        cat=np.ones((2,4,24))
        info=(np.array([8200,8200]),np.ones(2),np.full((2,4),6000),np.array([16000,16000]),np.full(2,200000),400000)
        return score,cold,delta,util,cat,info
    def test_sequential(self):
        args=self.inputs()
        s,b,p,w=choose70(*args)
        np.testing.assert_array_equal(p,[[1,0,1,0]]*2)
        np.testing.assert_array_equal(b,[36200]*2)
        args[2][:,[0,1,2,3,4,5,7,8,9,10]]=1e5
        args[5][2][:,[1,3]]=45000
        again=choose70(*args)
        for a,t in zip((s,b,p,w),again):np.testing.assert_array_equal(a,t)
    def test_nested_protected(self):
        args=self.inputs()
        args[5][4][:]=98000
        first=choose70(*args)
        args[3][:,:,2:]=1e5
        args[4][:,2:]=0
        args[5][0][:]=20000
        args[2][:,6:]=1e5
        for a,t in zip(first,choose70(*args)):np.testing.assert_array_equal(a,t)
        self.assertFalse(first[3].any())
    def test_reserve(self):
        args=self.inputs()
        args[5][4][:]=16000+53247
        s,b,p,w=choose70(*args)
        self.assertFalse(p.any())
        np.testing.assert_array_equal(s,args[0])
if __name__=='__main__':unittest.main()
