from bench22 import lock
from data23 import *
PRIMARY='conditional'
MAIN=.12
MIN_GAIN=.001
def check(create=False):
    lock()
    files=['data23.py','nasab/sequential23.py','run23.py','infer23.py','train23.py','freeze23.py','gather23.py',
           'expand23.py','extract23.py','extract_more23.py','pins23.json','extra23.json','results/lock22.json']+[
           'results/'+s for s in ('sizes21_23.json','sizes22_23.json','sizes23_23.json','steps23.json','cal23.json',
                                'pilot23.csv','refined23.csv','selection23.csv','inventory23.json')]
    d={n:sha(Path(n).read_bytes()) for n in files}
    path=R/'lock23.json'
    if create:
        if path.exists():raise FileExistsError(path)
        save(path,d)
    elif load(path)!=d:raise ValueError('changed')
if __name__=='__main__':
    save(R/'cal23.json',partition(source(23))[0])
    check(True)
