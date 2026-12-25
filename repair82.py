from pathlib import Path
import numpy as np,shutil
R=Path('results')
archive=R/'pre_cap82'
def limited(x):
    out=x.copy()
    active=x[...,2]==1
    length=np.rint(np.expm1(x[...,12:14].astype('d'))).astype(int)
    too_big=active&(length.max(-1)>24576)
    assert np.all(x[...,0][too_big]>=24576+2048)
    out[too_big,1:]=0
    out[too_big,1]=-1
    return out,too_big
def preserve(path):
    saved=archive/path.name
    if not saved.exists():shutil.copy2(path,saved)
if __name__=='__main__':
    archive.mkdir(exist_ok=True)
    for key in ['net64_*.pt','set65_*.pt','dev64.npz','dev65.npz','counter70.npz','values70.npy','policy70_*.npz']:
        for path in R.glob(key):preserve(path)
    for kind in ('support61','nested64'):
        count=0
        for path in R.glob(kind+'_*.npz'):
            with np.load(path) as f:data=dict(f)
            x,bad=limited(data['x'])
            if bad.any():
                preserve(path)
                data['x']=x
                tmp=path.with_suffix('.stage.npz')
                np.savez_compressed(tmp,**data)
                tmp.replace(path)
                count+=bad.sum()
        print(kind,count,flush=True)
