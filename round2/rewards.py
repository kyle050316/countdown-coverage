"""Single-update score-function weights. No centering of dependent singleton rewards."""
from collections import Counter
import math

METHODS = ('binary', 'coverage', 'correctness', 'fixed', 'adaptive')


def weights(signatures, method, lam=1., target_n=8):
    n = len(signatures)
    assert n >= max(3, target_n)
    counts = Counter(s for s in signatures if s is not None)
    c = [float(s is not None) for s in signatures]
    q = sum(c) / n
    collision = [(counts[s]-1)/(n-1) if s is not None else 0. for s in signatures]
    collision_mean = sum(collision)/n
    singleton = [float(s is not None and counts[s] == 1) for s in signatures]
    # Average original singleton over all target_n subsets containing this response.
    soft = [math.comb(n-counts[s], target_n-1)/math.comb(n-1,target_n-1)
            if s is not None and n-counts[s]>=target_n-1 else 0. for s in signatures]
    if method == 'binary':
        std = math.sqrt(sum((x-q)**2 for x in c)/(n-1))
        a = [(x-q)/(std+1e-4) for x in c]
    elif method == 'coverage':
        a = [n/(n-1)*(x-q)-n/(n-2)*(l-collision_mean) for x,l in zip(c,collision)]
    elif method == 'correctness':
        a = [2*x for x in c]
    elif method in ('fixed', 'adaptive'):
        coefficient = 1. if method=='fixed' else lam
        a = [coefficient*x+s for x,s in zip(c,soft)]
    else:
        raise ValueError(method)
    return a, {'q':q, 'correct':sum(c), 'unique':len(counts), 'all_wrong':float(not counts),
               'all_correct':float(all(c)), 'zero_weight_group':float(not any(abs(x)>1e-12 for x in a)),
               'collision_group':float(any(v>1 for v in counts.values())),
               'multi_class_group':float(len(counts)>1), 'singleton_correct':sum(singleton),
               'soft_singleton_sum':sum(soft), 'collision':collision_mean}


def update_lambda(lam, ema, q, qmin, rate=.05, cap=5., decay=.9):
    ema = q if ema is None else decay*ema+(1-decay)*q
    return min(cap,max(0.,lam+rate*(qmin-ema)/max(qmin,.05))), ema
