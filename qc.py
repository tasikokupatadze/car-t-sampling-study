from label import *
parts=[]
for i in range(2):
 with h5py.File(f'mapping_inputs/ref{i}.h5ad') as f:
    ids=hcol(f['obs'],'donor_id')
    meta={k:hcol(f['obs'],k) for k in ['assay','tissue','disease']}
    print({k:np.unique(v) for k,v in meta.items()})
    mt=np.array([x.upper().startswith('MT-') for x in hcol(f['raw/var'],'feature_name')])
    print('Mito genes',mt.sum())
    a=f['raw/X'];ip=a['indptr'][:]
    for start in range(0,len(ids),3000):
        end=min(len(ids),start+3000)
        z=read_rows(a,start,end,ip)
        z.eliminate_zeros()
        assert (z.data>=0).all() and np.array_equal(z.data,z.data.round())
        u=z.sum(1).A1
        parts.append(pd.DataFrame(dict(patient=ids[start:end],UMI=u,genes=np.diff(z.indptr),mt_percent=100*z[:,mt].sum(1).A1/u)))
t=pd.concat(parts)
out=t.groupby('patient').median()
out['cells']=t.groupby('patient').size()
print(out.describe())
out.to_csv('qc.csv')
