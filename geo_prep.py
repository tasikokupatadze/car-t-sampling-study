from pathlib import Path
import numpy as np,pandas as pd, scipy.sparse as sp, gzip, time
from scipy.io import mmread
from sklearn.feature_selection import f_classif
from threadpoolctl import threadpool_limits
import warnings
root=Path('geo')
z=pd.read_csv('m.gz',sep='\t',usecols=['Library','BARCODE','Patient_ID','Product','response_3m','broad_cluster_annotation','nCount_RNA','sequencing_pool'])
assert not z.duplicated(['Library','BARCODE']).any()
# Exclude the controls-only library with no exact name match. Never guess a library alias.
assert set(z.loc[z.Library=='Anna_CART_5','response_3m'])=={'Healthy'}
z=z.loc[z.Library!='Anna_CART_5'].copy()
out=[];genes=None;checks=[]
for name,t in z.groupby('Library'):
    lab=t.response_3m.isin(['Healthy','???']).values
    for tries in range(160):
        files=list(root.glob('*_'+name+'_matrix.mtx.gz'))
        if len(files):break
        time.sleep(2)
    assert len(files)==1,name
    file=files[0]; prefix=str(file).split('matrix.mtx.gz')[0]
    symbols=pd.read_csv(prefix+'features.tsv.gz',sep='\t',header=None)
    ids=pd.read_csv(prefix+'barcodes.tsv.gz',sep='\t',header=None).iloc[:,0]
    loc=pd.Index(ids).get_indexer(t.BARCODE)
    assert min(loc)>=0 and len(set(loc))==len(t)
    if genes is None:genes=symbols.iloc[:,0].tolist()
    assert genes==symbols.iloc[:,0].tolist()
    tmp=root/(name+'.npz')
    if not tmp.exists():
        with threadpool_limits(1):A=mmread(file).T.tocsr().astype('float32')[loc]
        assert A.shape==(len(t),len(genes))
        sp.save_npz(tmp,A,compressed=False)
        del A
    B=sp.load_npz(tmp)
    u=np.asarray(B.sum(1)).ravel()
    checks.append([name,files[0].name.split('_')[0],len(t),int(sum(loc>=0)),int((t.nCount_RNA.values==u).sum()),np.corrcoef(u,t.nCount_RNA)[0,1]])
    print(checks[-1],flush=True)
    if lab.sum():out.append((B[lab],t.broad_cluster_annotation.values[lab]))
    del B
A=sp.vstack([x for x,y in out])
labels=np.concatenate([y for x,y in out])
def normalized(A):
    b=A.multiply(10000/np.maximum(1,np.asarray(A.sum(1)))).tocsr()
    np.log1p(b.data,out=b.data)
    return b
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    v=f_classif(normalized(A),labels)[0]
use=np.argsort(np.where(np.isfinite(v),v,-1),kind='stable')[-400:]
del A,out
batch=[];raw=[];metadata=[]
for name,t in z.groupby('Library'):
    B=sp.load_npz(root/(name+'.npz'))
    raw.append(B[:,use].toarray())
    batch.append(normalized(B)[:,use].toarray())
    metadata.append(t)
    del B
meta=pd.concat(metadata,ignore_index=True)
assert len(meta)==len(z)
meta.to_csv('geo/meta.csv',index=False)
pd.DataFrame(checks,columns=['library','GSM','n','barcodes_matched','exact_umi','umi_correlation']).to_csv('geo/checks.csv',index=False)
np.save('geo/x.npy',np.vstack(batch));np.save('geo/raw.npy',np.vstack(raw))
print('Data ready',len(meta),np.min(np.vstack(raw).sum(1)),flush=True)
