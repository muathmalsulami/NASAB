from nasab.router21 import routers
from model20 import train_heads,mix,calibrate,metrics,np,write
from refine20 import improve
from data21 import masked,cohorts

def predict(a,b,t,rows):
    obs=masked(t)+rows
    heads=train_heads(a,b,obs)
    scores=mix(b,heads)
    improve(b,heads,scores)
    y=np.array([float(not r['truth']) for r in t])
    near=np.array([r['near'] for r in t])
    g=scores['generic'];s=scores['unpaired']
    out,w=routers(obs,g,s,y,near)
    from nasab.refined21 import refined
    delta,weights=refined(obs,scores['no_specialist'],s,y)
    out.update(delta);w.update(weights)
    for key in ['generic','unpaired','specialist','no_specialist']:
        out['orig_'+key]=scores[key][len(t):]
    return out,w

def develop():
    results=[]
    for i,(a,b,t,cal,c) in enumerate(cohorts()):
        scores,w=predict(a,b,t,masked(cal+c))
        for name,s in scores.items():
            p,_=calibrate((s,-s),cal)
            row=dict(model=name,fold=i,**metrics(c,s[len(cal):],p))
            for flag,k in [(True,'near'),(False,'far')]:
                mask=np.array([r['near']==flag for r in c])
                row[k]=np.mean((p[mask]-[int(not r['truth']) for r in c if r['near']==flag])**2)
            results.append(row)
    write('refined21.csv',results)
    for n in scores:
        print(n,*(round(np.mean([r[m] for r in results if r['model']==n]),5) for m in ('brier','near','far','band')))
if __name__=='__main__':develop()

