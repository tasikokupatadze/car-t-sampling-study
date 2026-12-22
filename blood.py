from pathlib import Path
import warnings
import numpy as np, pandas as pd, scipy, sklearn, matplotlib
from scipy.stats import rankdata, spearmanr
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, LeaveOneOut
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score, precision_score, recall_score
from threadpoolctl import threadpool_limits
from IPython.display import display, Image
import matplotlib.pyplot as plt
thread_limit=threadpool_limits(limits=1)
SEED=20261219
R=100
B=2000
P=499
SIZES=[50,100,200,400,600,800,1000,1500,2000]
OUT=Path('CAR_T_study')
OUT.mkdir(exist_ok=True)
def save(d,name):
    d.to_csv(OUT/(name+'.csv'),index=False,float_format='%.12g')
def preview(d):
    display(d.round(3))
from sklearn.metrics import average_precision_score
def fit_model(name, X, labels,seed):
    if name=='LR':
        est=make_pipeline(StandardScaler(),LogisticRegression(C=0.05,solver='lbfgs',max_iter=1000))
    elif name=='RF':
        est=RandomForestClassifier(n_estimators=150,max_depth=4,min_samples_leaf=3,
                                   max_features='sqrt',random_state=seed,n_jobs=1)
    return est.fit(X,labels)
def folds(labels,seed=SEED):
    return list(StratifiedKFold(5,shuffle=True,random_state=seed).split(np.zeros(len(labels)),labels))
def oof(X,labels,name='LR',seed=SEED,split=None,keep=False):
    out=np.full(len(labels),np.nan)
    store={}
    for j,(train,test) in enumerate(folds(labels,seed) if split is None else split):
        assert not set(train).intersection(test) and np.isnan(out[test]).all()
        if name=='Prior':
            out[test]=labels[train].mean()
        else:
            model=fit_model(name,X[train],labels[train],seed+j)
            out[test]=model.predict_proba(X[test])[:,1]
            if keep:store[j]=(model,test)
    assert np.isfinite(out).all()
    return (out,store) if keep else out
def metrics(label,p):
    a=p>=.5
    pos=p[label==1];neg=p[label==0]
    pair_stats={} if len(label)>7 else dict(n_pairs=len(pos)*len(neg),positive_n=len(pos),negative_n=len(neg),rank_step=1/(len(pos)*len(neg)),rank_losses=(pos[:,None]<neg).sum(),rank_ties=(pos[:,None]==neg).sum())
    return dict(**pair_stats,majority=np.maximum(np.mean(label),1-np.mean(label)),average_precision=average_precision_score(label,p),accuracy=(a==label).mean(),balanced_accuracy=balanced_accuracy_score(label,a),
                auroc=roc_auc_score(label,p),precision=precision_score(label,a,zero_division=0),
                recall=recall_score(label,a),f1=f1_score(label,a,zero_division=0),
                brier=np.mean((p-label)**2),TP=np.sum(a&(label==1)),FP=np.sum(a&(label==0)),
                TN=np.sum(~a&(label==0)),FN=np.sum(~a&(label==1)))
def rng(*keys):return np.random.default_rng([SEED,*keys])
def ci(v):return np.nanquantile(v,[.025,.975])
def boot_auc(label,score,seed=0):
    if len(np.unique(label))<2:return np.nan,np.nan
    g=rng(13,seed)
    a,b=score[label==1],score[label==0]
    u=g.choice(a,(B,len(a),1)); v=g.choice(b,(B,1,len(b)))
    return ci(((u>v)+.5*(u==v)).mean((1,2)))
def summary(label,p):
    s=metrics(label,p)
    s['auc_lo'],s['auc_hi']=boot_auc(label,p)
    ix=rng(20).integers(len(label),size=(B,len(label)))
    s['acc_lo'],s['acc_hi']=ci(((p>=.5)==label)[ix].mean(1))
    s['brier_lo'],s['brier_hi']=ci(((p-label)**2)[ix].mean(1))
    return s


def holm(ps):
    ps=np.array(ps)
    order=ps.argsort()
    vals=np.minimum(1,np.maximum.accumulate(ps[order]*np.arange(len(ps),0,-1)))
    return vals[order.argsort()]

def patient_contrast(u,s,t,key):
    # Compare s minus t using identical class-stratified patient bootstrap samples.
    g=rng(618,len(u))
    i,j=[g.choice(np.flatnonzero(u==v),size=(B,int(sum(u==v)))) for v in [1,0]]
    def vals(q):
        a=q[i][:,:,None];b=q[j][:,None,:]
        return ((a>b)+.5*(a==b)).mean((1,2)),((q[i]>=.5).sum(1)+(q[j]<.5).sum(1))/len(u)
    x,z=vals(s);v,w=vals(t)
    return dict(contrast=key,auc_diff=roc_auc_score(u,s)-roc_auc_score(u,t),auc_lo=ci(x-v)[0],auc_hi=ci(x-v)[1],
                acc_diff=np.mean((s>=.5)==u)-np.mean((t>=.5)==u),acc_lo=ci(z-w)[0],acc_hi=ci(z-w)[1])

def positive_score(est, A):
    # The clinical endpoint is complete response. Check column order against the actual model.
    assert list(est.classes_)==[0,1]
    p=est.predict_proba(A)
    assert np.allclose(p.sum(1),1)
    return p[:,list(est.classes_).index(1)]

# Each paired figure is saved at high resolution and in vector format.
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,
 'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#bbc9d3',
 'axes.titleweight':'bold','axes.titlelocation':'left','text.color':'#142c42',
 'axes.labelcolor':'#334e63','xtick.color':'#385266','ytick.color':'#385266',
 'axes.titlepad':12,'axes.labelpad':7,'legend.frameon':False,'pdf.fonttype':42})
navy,teal,red,gray,gold='#193a56','#008479','#b44432','#758896','#ad720c'
def pair():
    fig,(a,b)=plt.subplots(1,2,figsize=(11,3.7),layout='constrained')
    for ax in [a,b]:
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e2e9ee')
        ax.tick_params(length=0,pad=5)
    return fig,a,b
def finish(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=210,facecolor='white')
    fig.savefig(OUT/(name+'.pdf'),facecolor='white')
    plt.close(fig)
    print('Figure',name)
def prop(a):return a/a.sum(axis=-1,keepdims=True)
clinical52=pd.read_csv('clinical52.csv')
published_rule=pd.read_csv('geo/reference_rule.csv')
blood=pd.read_csv('geo/blood.csv')
bloodcm=pd.read_csv('geo/blood_cm.csv')
bloodcheck=pd.read_csv('geo/checks.csv')
def blood_validation():
    from sklearn.metrics import average_precision_score
    columns=['B_lymphocytes','CD4_Tcells','CD8_Tcells','MAIT','Myeloid','Nkcells']
    source=blood[blood.mapper=='published'].set_index('Patient_ID').sort_index()
    u=(source.response_3m=='R').to_numpy(int)
    assert len(u)==52 and u.sum()==36 and source.index.is_unique
    f={};out=[];shifts=[];scores=source[['response_3m','Product']].copy()
    for key,t in blood.groupby('mapper'):
        a=t.set_index('Patient_ID').loc[source.index]
        assert np.array_equal(a[columns].sum(1),source[columns].sum(1))
        assert np.array_equal(a.response_3m,source.response_3m)
        f[key]=prop(a[columns].to_numpy())
    def record(alg,train,test,p,threshold=True):
        scores[alg+'_'+train+'_'+test]=p
        stats=summary(u,p) if threshold else dict(auroc=roc_auc_score(u,p),average_precision=average_precision_score(u,p),
                    auc_lo=boot_auc(u,p)[0],auc_hi=boot_auc(u,p)[1])
        out.append(dict(model=alg,train=train,test=test,**stats))
    for alg in ['LR','RF']:
        for train in f:
            _,trained=oof(f[train],u,alg,keep=True)
            for test in f:
                p=np.zeros(len(u))
                for est,te in trained.values():p[te]=positive_score(est,f[test][te])
                record(alg,train,test,p)
    record('LR','product','product',oof(pd.get_dummies(source.Product,dtype=float).values,u))
    for key in f:
        record('B_fraction',key,key,f[key][:,0],False)
    for alg in ['LR','RF','B_fraction']:
        for start,stop in [('logistic','scANVI'),('published','scANVI'),('published','logistic')]:
            ref=scores[alg+'_'+start+'_'+start].values
            for train in ([stop] if alg=='B_fraction' else [stop,start]):
                t=scores[alg+'_'+train+'_'+stop].values
                row=patient_contrast(u,t,ref,alg+' '+train+'/'+stop+' minus '+start+'/'+start)
                if alg=='B_fraction':row={k:v for k,v in row.items() if not k.startswith('acc')}
                shifts.append(row)
    out=pd.DataFrame(out);s=pd.DataFrame(shifts)
    save(out,'blood_performance');save(s,'blood_shifts');save(scores.reset_index(),'blood_scores')
    for tab,nm in [(blood,'blood_counts'),(bloodcm,'blood_confusion'),(bloodcheck,'blood_barcode_checks')]:save(tab,nm)
    preview(out[out.train==out.test][['model','train','auroc','auc_lo','auc_hi','average_precision','accuracy','majority']])
    preview(s[s.contrast.str.endswith('logistic/logistic')])
    # Marker analysis is exploratory. Account for the six candidate proportions with Holm.
    g=rng(771);U=g.permuted(np.tile(u,(9999,1)),axis=1)
    t=[]
    for col,v in zip(columns,f['published'].T):
        r=rankdata(v)
        auc=roc_auc_score(u,v)
        dist=(U@r-36*37/2)/(36*16)
        t.append([col,auc,(1+sum(abs(dist-.5)>=abs(auc-.5)-1e-12))/10000])
    tt=pd.DataFrame(t,columns=['marker','auroc','p']);tt['holm6']=holm(tt.p)
    save(tt,'blood_markers');preview(tt)
    fig,a,b=pair()
    for j,(model,desc) in enumerate([('B_fraction','B fraction'),('LR','Logistic'),('RF','Forest')]):
        tab=out[(out.model==model)&(out.train==out.test)].set_index('train')
        for k,(name,color) in enumerate([('published',navy),('logistic',teal),('scANVI',red)]):
            r=tab.loc[name];m=r.auroc
            a.errorbar(m,j+.18*(k-1),xerr=[[m-r.auc_lo],[r.auc_hi-m]],fmt='o',capsize=3,color=color,label=name if j==0 else None)
    a.set(yticks=[0,1,2],yticklabels=['B fraction','Logistic','Forest'],xlabel='AUROC with 95% patient intervals',xlim=(.2,1))
    a.axvline(.5,ls=':',color=gray);a.set_title('Blood study  •  52 patients');a.legend(ncol=3,fontsize=8,loc='lower center');a.set_ylim(-.8,2.4)
    for label,color in [('R',teal),('NR',red)]:
        sel=source.response_3m==label
        b.scatter(f['logistic'][sel,0],f['scANVI'][sel,0],label=label,facecolors='none',edgecolors=color,alpha=.8)
    b.plot([0,1],[0,1],':',color=gray);b.legend();b.set(xlabel='Logistic mapping',ylabel='scANVI mapping')
    b.set_title('B-cell fractions for the same patients')
    finish(fig,'19_blood')
blood_validation()
def marker_check():
    from scipy.stats import fisher_exact
    rows=[];calls=published_rule.set_index('Patient_ID').sort_index()
    use=['B_lymphocytes','CD4_Tcells','CD8_Tcells','MAIT','Myeloid','Nkcells']
    u=calls.response_3m.eq('R').to_numpy(int)
    status=calls.B_presence_30c_1percent.eq('B_cell_positive').to_numpy()
    assert len(status)==52 and status.sum()==12
    for key,t in blood.groupby('mapper'):
        z=t.set_index('Patient_ID').loc[calls.index]
        n=z[use].sum(axis=1)
        assert np.array_equal(n,calls.total_cells)
        if key=='published':assert np.array_equal(z.B_lymphocytes,calls.B_count)
        a=((z.B_lymphocytes>=30)&(z.B_lymphocytes/n>=.01)).to_numpy()
        if key=='published':assert np.array_equal(a,status)
        calls[key]=a
        result=metrics(u,a.astype(float))
        p=fisher_exact([[result['TP'],result['FP']],[result['FN'],result['TN']]],alternative='two-sided')[1]
        rows.append(dict(mapper=key,changes=sum(status!=a),fisher_unadjusted=p,**result))
    save(calls.reset_index(),'blood_rule_calls')
    t=pd.DataFrame(rows);save(t,'blood_rule');preview(t[['mapper','changes','TP','FP','TN','FN','auroc','fisher_unadjusted']])
marker_check()
def marker_followup():
    from scipy.stats import hypergeom,binomtest,fisher_exact
    from math import comb
    t=clinical52.set_index('Patient_ID').sort_index()
    src=published_rule.set_index('Patient_ID').sort_index()
    assert t.index.is_unique and t.index.equals(src.index) and len(t)==52
    for col in ['response_3m','B_count','total_cells','B_presence_30c_1percent']:
        assert np.array_equal(t[col],src[col])
    for _,m in blood.groupby('mapper'):
        z=m.set_index('Patient_ID').loc[t.index]
        assert np.array_equal(t.Product,z.Product)
        assert np.array_equal((z.B_lymphocytes>=30)&(z.B_lymphocytes>=.01*t.total_cells),t.B_presence_30c_1percent.eq('B_cell_positive'))
    u=t.response_3m.eq('R')
    hit=t.B_presence_30c_1percent.eq('B_cell_positive')
    TP=int((u&hit).sum());FP=int((~u&hit).sum());TN=int((~u&~hit).sum());FN=int((u&~hit).sum())
    assert (TP,FP,TN,FN)==(12,0,16,24)
    rates=[]
    for name,k,m in [('PPV',TP,TP+FP),('recall',TP,TP+FN),('specificity',TN,TN+FP),('NPV',TN,TN+FN),('prevalence',TP+FN,len(t))]:
        lo,hi=binomtest(k,m).proportion_ci(confidence_level=.95,method='exact')
        rates.append([name,k,m,k/m,lo,hi])
    rates=pd.DataFrame(rates,columns=['statistic','success','denominator','estimate','lo','hi'])
    save(rates,'marker_exact');preview(rates)
    one=hypergeom.sf(TP-1,len(t),sum(u),sum(hit))
    two=fisher_exact([[TP,FP],[FN,TN]],alternative='two-sided')[1]
    # At the observed maximum of 12, every product stratum has to attain its own maximum.
    strat=np.prod([hypergeom.pmf(hit[s].sum(),len(s),u[s].sum(),hit[s].sum()) for s in t.groupby('Product').groups.values()])
    tests=pd.DataFrame({'test':['one_sided_enrichment','two_sided_Fisher','one_sided_within_product'],'p':[one,two,strat]})
    save(tests,'marker_exact_tests');preview(tests)
    pos=t[u].copy();pos['flagged']=hit[u]
    counts=pd.crosstab(pos.Product,pos.flagged).reindex(columns=[True,False])
    save(counts.rename(columns={True:'flagged',False:'missed'}).reset_index(),'marker_products')
    a,b,c=counts.sum(1).to_numpy()
    mass=lambda i,j:comb(int(a),i)*comb(int(b),j)*comb(int(c),12-i-j)
    ref=mass(*counts.iloc[:2,0])
    masses=[mass(i,j) for i in range(13) for j in range(13-i)]
    assert sum(masses)==comb(36,12)
    pp=sum(x for x in masses if x<=ref)/sum(masses)
    rows=[]; desc=[]
    for k,col in enumerate(['prior_lines','interval_days','total_cells']):
        d=pos.dropna(subset=[col]).copy()
        flag=d.flagged.to_numpy();val=d[col].values
        for identify,ix in [('flagged',flag),('missed',~flag)]:
            vv=val[ix]
            desc.append([col,identify,len(vv),*np.quantile(vv,[.25,.5,.75]),min(vv),max(vv)])
        # Two-sided permutation of the rank sum, centered at its conditional null mean.
        for stratify in ([False,True] if col=='interval_days' else [False]):
            groups=[np.where(d.Product.values==v)[0] for v in sorted(d.Product.unique())] if stratify else [np.arange(len(d))]
            g=rng(651,k,int(stratify));null=np.zeros(99999);obs=0
            for ix in groups:
                rank=rankdata(val[ix]);rank-=rank.mean()
                f=flag[ix]
                obs+=rank[f].sum()
                null+=g.permuted(np.tile(rank,(len(null),1)),axis=1)[:,f].sum(1)
            pv=(1+sum(abs(null)>=abs(obs)-1e-12))/(1+len(null))
            rows.append([col,('product_stratified' if stratify else 'marginal'),pv])
    rows.append(['product','exact_2_by_3',pp])
    tests=pd.DataFrame(rows,columns=['variable','contrast','p'])
    family=(tests.variable.isin(['prior_lines','interval_days','product']))&(tests.contrast!='product_stratified')
    tests.loc[family,'holm3']=holm(tests.loc[family,'p'])
    desc=pd.DataFrame(desc,columns=['variable','group','n','q25','median','q75','min','max'])
    save(desc,'marker_responder_descriptives');save(tests,'marker_responder_tests')
    preview(desc);preview(tests);preview(counts)

marker_followup()
