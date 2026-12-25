from model20 import *

def improve(b,heads,out):
    k=len(b)
    mask=np.array([r['near'] for r in b])
    y=np.array([not r['truth'] for r in b])
    def estimate(keys,reg=.05):
        mat=np.column_stack([heads[key] for key in keys])
        x=np.clip(StandardScaler().fit(mat[:k][mask]).transform(mat),-4,4)
        clf=LogisticRegression(C=reg,max_iter=600).fit(x[:k][mask],y[mask])
        return clf.decision_function(x[k:])
    def compose(keys,reg=.05):
        subset=[key for key in keys if 'contrast' not in key]
        return .5*(estimate(keys,reg)+estimate(subset,reg))
    out['simplified']=estimate([n for n in heads if 'contrast' not in n])
    out['coherent']=compose(list(heads))
    out['regularized']=compose(list(heads),.015)
    out['no_links']=compose([n for n in heads if n.startswith('base')])
    out['no_specialist']=compose([n for n in heads if 'near' not in n])
    out['specialist']=compose([n for n in heads if 'near' in n])
    out['focus']=.5*(out['coherent']+out['specialist'])
    out['focus_no_links']=.5*(out['no_links']+compose([n for n in heads if n.startswith('base_near')]))
    out['extra_only']=estimate([n for n in heads if n.endswith('_et')])

if __name__=='__main__':develop(True)
