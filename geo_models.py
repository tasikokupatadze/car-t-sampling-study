def run_scan(pack,lineage):
    import scvi, torch, anndata as ad
    import numpy as np, pandas as pd
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.metrics import confusion_matrix
    scvi.settings.seed=20261219
    torch.set_num_threads(2)
    train,valid,target,train_y,test_y,test_id,external_id,genes=pack
    train,valid,target=[np.asarray(a.toarray() if hasattr(a,'toarray') else a,dtype=np.float32) for a in [train,valid,target]]
    keep=train.sum(1)>0
    train=train[keep]; train_y=train_y[keep].astype(str)
    assert len(set(train_y))==6
    assert np.min(target.sum(1))>0 and np.min(valid.sum(1))>0
    def dataset(a,batch,labels):
        obj=ad.AnnData(X=a)
        obj.var_names=genes.astype(str)
        obj.obs['source']=pd.Categorical(batch,categories=['Reference','Query'])
        obj.obs['label']=pd.Categorical(labels,categories=sorted(set(train_y))+['Unknown'])
        return obj
    obj=dataset(np.vstack([train,target]),['Reference']*len(train)+['Query']*len(target),
                 list(train_y)+['Unknown']*len(target))
    test=dataset(valid,['Query']*len(valid),['Unknown']*len(valid))
    scvi.model.SCVI.setup_anndata(obj,batch_key='source',labels_key='label')
    model=scvi.model.SCVI(obj,n_hidden=128,n_latent=12,n_layers=1,gene_likelihood='nb')
    opts=dict(accelerator='cpu',devices=1,batch_size=512,enable_progress_bar=False,
               enable_model_summary=False,logger=False,train_size=1.,early_stopping=False)
    print('SCVI fit',lineage,train.shape,valid.shape,target.shape,flush=True)
    model.train(max_epochs=20,**opts)
    transfer_model=scvi.model.SCANVI.from_scvi_model(model,unlabeled_category='Unknown')
    print('SCANVI fit',flush=True)
    transfer_model.train(max_epochs=20,**opts)
    assigned=np.asarray(transfer_model.predict(test,batch_size=1024))
    extlabels=np.asarray(transfer_model.predict(obj,batch_size=1024))[-len(target):]
    real=test_y.astype(str)
    return assigned
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
m=pd.read_csv('geo/meta.csv')
q=m.response_3m.isin(['R','NR']).values
a=m[q].copy()
lab=m.broad_cluster_annotation.to_numpy()
pidx=a.Patient_ID.values
assert len(set(pidx))==52
refs=m[~q]
assert not set(refs.Patient_ID).intersection(pidx)
print(len(refs),len(a),refs.broad_cluster_annotation.value_counts())
d=np.load('geo/raw.npy')
adj=a.groupby('Patient_ID').sample(n=100,random_state=20261219).index
pack=[d[~q],d[q],d[adj],lab[~q],lab[q],pidx,m.loc[adj,'Patient_ID'].values,np.array(['g'+str(i) for i in range(400)])]
result=run_scan(pack,'blood')
np.save('geo/s.npy',result.astype(str))
x=np.load('geo/x.npy')
model=LogisticRegression(C=.1,max_iter=4000).fit(x[~q],lab[~q])
print(model.n_iter_)
l=model.predict(x[q])
tot=[];cm=[]
for key,t in [('published',lab[q]),('logistic',l),('scANVI',result)]:
    a['predicted']=t
    z=pd.crosstab([a.Patient_ID,a.Product,a.response_3m],a.predicted).reset_index()
    z.Patient_ID=z.Patient_ID.map({p:'g%03d'%(j+1) for j,p in enumerate(sorted(set(pidx)))})
    tot.append(z.assign(mapper=key))
    cm.append(pd.crosstab(a.broad_cluster_annotation,a.predicted).reset_index().assign(mapper=key))
    print(key,len(z),np.mean(lab[q]==t))
pd.concat(tot).fillna(0).to_csv('geo/blood.csv',index=False)
pd.concat(cm).fillna(0).to_csv('geo/blood_cm.csv',index=False)
