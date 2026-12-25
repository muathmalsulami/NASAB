from bench22 import *
import joblib
CACHE=Path('../../work/models23')
def earlier(v):
    return order(load(R/f'steps{v}_22.json'))
def train():
    return Engine(earlier_raw(18)+earlier_raw(19),earlier_raw(20))
def earlier_raw(v):
    return load(R/f'steps{v}_22.json')
if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    with threadpool_limits(1):
        m=train()
        from joblib.externals import cloudpickle
        (CACHE/'engine.bin').write_bytes(cloudpickle.dumps(m))
        m=joblib.load(CACHE/'engine.bin')
        print('trained',flush=True)
        for v in [21,22]:
            rows=earlier(v)
            x=design(rows)
            p=m.stage(x,0)
            q=m.stage(np.c_[x,np.stack(list(map(extra,rows)))],1)
            np.savez(CACHE/f'old{v}.npz',x=x,**p,**{'full_'+n:y for n,y in q.items()})
            print(v,flush=True)

