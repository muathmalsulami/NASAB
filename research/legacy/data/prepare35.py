from history35 import *
from primary32 import primary
import rivals32
EXTRA=('28','29','30','30b','31','31b')
def ready(tag,engine):
    rows=hold30(tag)
    if not (R/f'primary{tag}.npy').exists():
        x=np.c_[primary(engine,rows),read31(rows,ROOT,True)]
        np.save(R/f'primary{tag}.npy',x)
    prepare(rows,tag)
    prep(rows,tag)
    if tag.startswith('35'):rivals32.prepare(rows,tag)
    print(tag,len(rows),flush=True)
if __name__=='__main__':
    with threadpool_limits(1):
        engine=load_engine()
        for t in sys.argv[1:] or EXTRA:ready(t,engine)
