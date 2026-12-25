import numpy as np

def guard31(v27,v30,v31):
    # Allow a large correction only when the two earlier estimates agree
    # with the new direction. No test labels or batch statistics.
    base=.6*v27+.4*v30
    gap=np.abs(v31-base)
    w=.35/(1.+gap**2+(v27-v30)**2)
    return base+w*(v31-base)
