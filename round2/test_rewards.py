import itertools
import math
import unittest
from rewards import weights, update_lambda


class RewardTests(unittest.TestCase):
    def test_degeneracy(self):
        sig = ['a','b']+[None]*14
        self.assertEqual(weights(sig,'fixed')[0],weights(sig,'correctness')[0])
        self.assertEqual(weights([None]*16,'adaptive')[0],[0.]*16)
        self.assertEqual(weights(['a']*16,'fixed')[0],[1.]*16)
        self.assertEqual(weights(['a']*16,'binary')[0],[0.]*16)

    def test_subset_average(self):
        sig=['a','a','a','b',None,None]
        actual=weights(sig,'fixed',target_n=3)[0]
        for j,s in enumerate(sig):
            rest=[k for k in range(len(sig)) if k!=j]
            vals=[float(s is not None and all(sig[k]!=s for k in subset)) for subset in itertools.combinations(rest,2)]
            self.assertAlmostEqual(actual[j],float(s is not None)+sum(vals)/len(vals))

    def test_unbiased_gradient(self):
        p=[.12,.23,.65]
        for n,target_n in [(4,4),(6,3)]:
            lam=.7
            actual=[0.]*3
            for ys in itertools.product(range(3),repeat=n):
                prob=math.prod(p[y] for y in ys)
                a,_=weights([y if y<2 else None for y in ys],'adaptive',lam,target_n)
                for j,y in enumerate(ys):
                    for k in range(3):actual[k]+=prob*a[j]*((y==k)-p[k])/n
            expected=[sum((lam+(1-p[i])**(target_n-1))*p[i]*((i==k)-p[k]) for i in range(2)) for k in range(3)]
            for a,b in zip(actual,expected): self.assertAlmostEqual(a,b,places=12)

    def test_dual_direction(self):
        self.assertGreater(update_lambda(1,None,.1,.2)[0],1)
        self.assertLess(update_lambda(1,None,.3,.2)[0],1)
        self.assertEqual(update_lambda(5,None,0,.2)[0],5)

    def test_policy_mask_and_microbatch(self):
        import torch
        from train_v2 import policy_loss
        mask=torch.tensor([[1,1,1],[1,1,0],[1,0,0]],dtype=torch.bool)
        a=torch.tensor([.3,-.4,.8],dtype=torch.float64)
        lp=torch.randn(3,3,dtype=torch.float64,requires_grad=True)
        policy_loss(lp,a,mask,3).backward()
        torch.testing.assert_close(lp.grad,-a[:,None]*mask/3)
        other=lp.detach().clone().requires_grad_()
        for sl in [slice(0,2),slice(2,3)]:policy_loss(other[sl],a[sl],mask[sl],3).backward()
        torch.testing.assert_close(other.grad,lp.grad)


if __name__=='__main__':unittest.main()
