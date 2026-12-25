from bench24 import *
from nasab.value25 import Value,acquire

MODES=['linear_one','linear_fixed','bayes','fixed','one','mi','diverse','linear','raw','shrink','stop']
def train_value():
    train=dataset('21')+dataset('22')
    p=np.vstack([np.load(CACHE/f'old{v}.npz')['blend'] for v in (21,22)])
    return Value().fit(*inputs(train,p),labels(train))

def trial(model,value,rows,p,rate,modes=MODES):
    cases,reader=inputs(rows,p);limit=budget(cases,rate)
    for method in modes:
        reads,cost,log,post=acquire(cases,reader,value,limit,method)
        heads=model.predict(cases,reads)
        for name,b in [('mix',heads['mix']),('lr',heads['lr']),('posterior',post),('fusion',.7*heads['mix']+.3*post)]:
            yield name+'_'+method,b,cost,log

def pilot():
    value=train_value()
    model=joblib.load(CACHE/'model24.bin')
    cal=dataset('23');test=dataset('r')
    g=np.load(CACHE/'dev24.npz')
    table=[]
    for a,b in zip(trial(model,value,cal,g['cal'],MAIN),trial(model,value,test,g['dev'],MAIN),strict=True):
        n,p,c,log=b
        prob=calibrator(a[1],labels(cal))(p)
        table.append(dict(model=n,rps=loss(prob,labels(test)).mean(),spent=c.sum(),reads=len(log)))
    table.sort(key=lambda r:r['rps'])
    write('pilot25.csv',table)
    print(table[:3])
if __name__=='__main__':
    with threadpool_limits(1):pilot()

