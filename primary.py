"""Run from locally prepared GSE241783 data. See README.md."""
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

from label import hcol
import h5py
parts=[]
for i,lineage in enumerate(['CD8','CD4']):
    with h5py.File(f'mapping_inputs/ref{i}.h5ad') as f:
        o=f['obs']
        parts.append(pd.DataFrame(dict(patient_id=hcol(o,'donor_id'),pet_3m=hcol(o,'3mo PET/CT'),
                  state=lineage+'_'+pd.Series(hcol(o,'cluster')),status=hcol(o,'CAR_status'))))
raw_cells=pd.concat(parts,ignore_index=True)
audit=raw_cells[['patient_id','pet_3m']].drop_duplicates().set_index('patient_id').sort_index()
assert len(audit)==59 and audit.index.is_unique
cohort=audit[audit.pet_3m.isin(['CR','PR','PD'])]
ids=cohort.index.values
y=cohort.pet_3m.eq('CR').astype(int).values
yo=cohort.pet_3m.isin(['CR','PR']).astype(int).values
counts=pd.crosstab(raw_cells.patient_id,raw_cells.state)
inputs={'counts':counts.reset_index()}
M=counts.loc[ids].to_numpy(int)
pos=raw_cells.query("status=='+'")
MP=pd.crosstab(pos.patient_id,pos.state).reindex(index=ids,columns=counts.columns,fill_value=0).to_numpy(int)
assert M.sum()==201014 and MP.sum()==123534
def prop(a):return a/a.sum(axis=-1,keepdims=True)
def entropy(a):
    q=prop(a)
    return -(q*np.log(np.where(q>0,q,1))).sum(axis=-1)
def simpson(a):return 1-(prop(a)**2).sum(axis=-1)
technical=pd.read_csv('qc.csv')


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

X=prop(M)
fitted={}
base_rows=[]
predictions=pd.DataFrame({'patient':ids,'CR':y,'OR':yo})
for j,(_,test) in enumerate(folds(y)):
    predictions.loc[test,'fold']=j+1
for scenario,features,labels in [('primary',X,y),('CAR_positive',prop(MP),y),('overall_response',X,yo)]:
    for model in ['Prior','LR','RF']:
        prob,models=oof(features,labels,model,keep=True)
        if scenario!='overall_response' and model!='Prior':fitted[scenario,model]=models
        predictions[scenario+'_'+model]=prob
        base_rows.append(dict(scenario=scenario,model=model,**summary(labels,prob)))
baseline=pd.DataFrame(base_rows)
save(baseline,'baseline')
save(predictions,'oof_predictions')
preview(baseline[['scenario','model','majority','accuracy','balanced_accuracy','auroc','auc_lo','auc_hi','brier']])

# Counts sampled without replacement give exactly the same composition distribution
# as drawing individual annotated cells. The population is reset for each draw.
def draw(g,m,n,r=R):
    return g.multivariate_hypergeometric(m,n,size=r,method='marginals')
def simulate(pool,counts,key):
    tables=[]
    for j,(model,test) in fitted[pool,'LR'].items():
        draws=[]; index=[]
        for i in test:
            for n in SIZES:
                if n>counts[i].sum():continue
                block=draw(rng(key,i,n),counts[i],n)
                assert np.all(block.sum(1)==n) and (block<=counts[i]).all()
                draws.append(block/n)
                index.extend([(ids[i],j+1,n,k+1,y[i]) for k in range(R)])
        t=pd.DataFrame(index,columns=['patient','fold','cells','repeat','CR'])
        A=np.vstack(draws)
        for name in ['LR','RF']:
            est,te=fitted[pool,name][j]
            assert np.array_equal(test,te)
            t[name]=est.predict_proba(A)[:,1]
        t['pool']=pool
        tables.append(t)
    return pd.concat(tables,ignore_index=True)
draws=pd.concat([simulate('primary',M,105),simulate('CAR_positive',MP,106)],ignore_index=True)
draws.to_csv(OUT/'draws.csv.gz',index=False,compression='gzip',float_format='%.12g')
long=draws.melt(['patient','pool','cells','CR','repeat'],value_vars=['LR','RF'],var_name='model',value_name='score')
for pool in ['primary','CAR_positive']:
    for name in ['LR','RF']:
        ix=(long.pool==pool)&(long.model==name)
        long.loc[ix,'full']=long.loc[ix,'patient'].map(predictions.set_index('patient')[pool+'_'+name])
long['call']=(long.score>=.5).astype(int)
long['correct']=long.call==long.CR
long['agree']=long.call==(long.full>=.5)
long['absdiff']=(long.score-long.full).abs()
gcols=['pool','model','patient','cells','CR']
samp=long.groupby(gcols,as_index=False).agg(mean=('score','mean'),sd=('score','std'),
    full=('full','first'),agreement=('agree','mean'),fraction_CR=('call','mean'),
    single_accuracy=('correct','mean'),mean_absolute_shift=('absdiff','mean'),n=('score','size'))
assert samp.n.eq(R).all()
samp['minority_fraction']=np.minimum(samp.fraction_CR,1-samp.fraction_CR)
samp['pair_disagreement']=2*samp.fraction_CR*(1-samp.fraction_CR)*R/(R-1)
samp['error']=((samp['mean']>=.5)!=samp.CR).astype(int)
samp['stable']=(samp.sd<.05)&(samp.agreement>=.95)
save(samp,'sampling_patient')
def by_size(d,comparison):
    rows=[]
    for (pool,name,n),a in d.groupby(['pool','model','cells']):
        ix=rng(111,n).integers(len(a),size=(B,len(a)))
        lo,hi=ci(a.single_accuracy.to_numpy()[ix].mean(1))
        rows.append(dict(comparison=comparison,pool=pool,model=name,cells=n,patients=len(a),
              majority=max(a.CR.mean(),1-a.CR.mean()),mean_sd=a.sd.mean(),median_sd=a.sd.median(),agreement=a.agreement.mean(),
              shift=a.mean_absolute_shift.mean(),single_accuracy=a.single_accuracy.mean(),
              acc_lo=lo,acc_hi=hi,ensemble_accuracy=1-a.error.mean(),
              ensemble_auc=roc_auc_score(a.CR,a['mean']),stable=a.stable.sum(),
              pair_disagreement=a.pair_disagreement.mean()))
    return pd.DataFrame(rows)
def eligible(s,limit):
    return (s.pool.eq('primary') & s.patient.isin(ids[M.sum(1)>=limit])) | (s.pool.eq('CAR_positive') & s.patient.isin(ids[MP.sum(1)>=limit]))
bycell=pd.concat([by_size(samp,'available'),by_size(samp[eligible(samp,2000)],'same_2000')])
save(bycell,'sampling_summary')
preview(bycell.query("comparison=='available' and pool=='primary' and model=='LR'"))

# Split variability is a sensitivity analysis. These runs are dependent.
runs=[]
for model in ['LR','RF']:
    for j in range(20):
        prob=oof(X,y,model,seed=SEED+j)
        runs.append(dict(model=model,split=j,**metrics(y,prob)))
    prob=oof(X,y,model,split=LeaveOneOut().split(X))
    runs.append(dict(model=model,split='LOO',**metrics(y,prob)))
repeats=pd.DataFrame(runs)
save(repeats,'split_sensitivity')
preview(repeats[repeats.split!='LOO'].groupby('model')[['auroc','majority','accuracy','brier']].agg(['min','median','max']))
# Fixed folds, shuffle labels within folds to retain class balance, refit the entire LR pipeline.
# No preprocessing uses the held-out donor. The null conditions on the fixed split.
null=[]
null_weights={j:[] for j in range(5)}
g=rng(101)
origfolds=folds(y)
observed=roc_auc_score(y,predictions.primary_LR)
for b in range(P):
    shuffled=y.copy()
    for _,test in origfolds:shuffled[test]=g.permutation(y[test])
    p,perm_models=oof(X,shuffled,split=origfolds,keep=True)
    for j,(est,_) in perm_models.items():
        sc,lr=est.steps[0][1],est.steps[1][1]
        coeff=lr.coef_[0]/sc.scale_
        null_weights[j].append(np.r_[coeff,lr.intercept_[0]-sc.mean_@coeff])
    null.append(roc_auc_score(shuffled,p))
perm_p=(1+sum(a>=observed-1e-12 for a in null))/(P+1)
save(pd.DataFrame({'permuted_LR_AUC':null}),'refit_null')
print('LR one-sided refit permutation p:',perm_p)

# Define sustained stability only on a common size grid. Missing = not reached.
mins=[]
for (pool,name,patient),a in samp.groupby(['pool','model','patient']):
    ceiling=1500 if pool=='primary' else 1000
    a=a[a.cells<=ceiling].sort_values('cells')
    for label,tol,agreement in [('main',.05,.95),('strict',.03,.975),('loose',.075,.90)]:
        passed=((a.sd<tol)&(a.agreement>=agreement)).to_numpy()
        kept=np.logical_and.accumulate(passed[::-1])[::-1]
        mins.append([pool,name,patient,label,tol,agreement,ceiling,a.cells[kept].min(),not kept.any()])
minima=pd.DataFrame(mins,columns=['pool','model','patient','rule','sd_limit','agreement_min','ceiling','first_sustained','censored'])
save(minima,'stability_thresholds')
def panel(pool,name,n):
    return samp.query('pool==@pool and model==@name and cells==@n').set_index('patient').loc[ids]
def paired_ci(a):
    diff=np.asarray(a)
    return [diff.mean(),*ci(rng(125).choice(diff,(B,len(diff))).mean(1))]
gaps=[]
for name in ['LR','RF']:
    for field in ['sd','agreement','single_accuracy','pair_disagreement']:
        change=panel('primary',name,1500)[field]-panel('primary',name,50)[field]
        gaps.append([name,field,*paired_ci(change)])
delta=pd.DataFrame(gaps,columns=['model','change_1500_minus_50','mean','lo','hi'])
save(delta,'paired_changes')
preview(delta)
# Disjoint diversity and stability pools, identical depth across patients.
# Repeated partitions reduce Monte Carlo noise. Only the final 35 summaries are independent units.
info=[]
disjoint_draws={}
for j,(model,test) in fitted['primary','LR'].items():
    scale,lr=model.steps[0][1],model.steps[1][1]
    w=lr.coef_[0]/scale.scale_
    for i in test:
        g=rng(210,i)
        disjoint_draws[i]=[]
        for rep in range(20):
            a=draw(g,M[i],300,1)[0]
            reservoir=draw(g,M[i]-a,1500,1)[0]
            sub=draw(g,reservoir,200)
            disjoint_draws[i].append(sub/200)
            p=model.predict_proba(sub/200)[:,1]
            q=prop(reservoir)
            # Finite-population variance of the linear logistic score for a simple random sample.
            fpc=(1500-200)/(1500-1)
            expected=np.sqrt(fpc*(q@((w-q@w)**2))/200)
            info.append([ids[i],rep,entropy(a),simpson(a),p.std(ddof=1),
                         (sub@w/200).std(ddof=1),expected])
part=pd.DataFrame(info,columns=['patient','partition','entropy300','simpson300','sd200','logit_sd','expected_logit_sd'])
save(part,'disjoint_partitions')
div=part.groupby('patient').mean().drop(columns='partition').loc[ids]
div['H_normalized']=div.entropy300/np.log(26)
div['H_full']=entropy(M)
div['pool_size']=M.sum(1)
for n in [200,600,1500]:
    z=panel('primary','LR',n)
    div[f'sd_{n}']=z.sd
    div[f'pair_flip_{n}']=z.pair_disagreement
    div[f'error_{n}']=z.error
div['first_sustained']=minima.query("pool=='primary' and model=='LR' and rule=='main'").set_index('patient').first_sustained
# A tied last rank encodes failure to reach stability. It is not an imputed cell count.
div['stability_rank']=div.first_sustained.fillna(np.inf).rank()
div['variance_ratio']=div.logit_sd/div.expected_logit_sd
save(div.rename_axis('patient').reset_index(),'diversity')
def ranktest(a,b,seed):
    a,b=np.asarray(a),np.asarray(b)
    def rank_unit(x):
        z=rankdata(x,axis=-1)
        z-=z.mean(-1,keepdims=True)
        return z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-12)
    u,v=rank_unit(a),rank_unit(b)
    r=u@v
    g=rng(250,seed)
    null=g.permuted(np.tile(v,(9999,1)),axis=1)@u
    idx=g.integers(len(a),size=(B,len(a)))
    boot=(rank_unit(a[idx])*rank_unit(b[idx])).sum(1)
    return [r,*ci(boot),(1+np.sum(np.abs(null)>=abs(r)-1e-12))/10000]
def holm(ps):
    ps=np.array(ps)
    order=ps.argsort()
    vals=np.minimum(1,np.maximum.accumulate(ps[order]*np.arange(len(ps),0,-1)))
    return vals[order.argsort()]
pairs=[('entropy300',b) for b in ['sd200','sd_200','sd_600','pair_flip_600','error_600','stability_rank','variance_ratio']]
pairs += [('simpson300','sd200'),('sd_600','error_600'),('pair_flip_600','error_600')]
assoc=pd.DataFrame([[a,b,*ranktest(div[a],div[b],k)] for k,(a,b) in enumerate(pairs)],
                   columns=['x','y','rho','lo','hi','p'])
# Primary entropy inference is based solely on refitted shuffled outcomes.
assoc.loc[0,'p']=np.nan
assoc.loc[1:,'p_holm']=holm(assoc.loc[1:,'p'])
save(assoc,'associations')
preview(assoc)
# Conditional association after controlling for ranks of cell count, score margin and fold.
Z=np.column_stack([np.ones(len(ids)),rankdata(M.sum(1)),rankdata(abs(predictions.primary_LR-.5)),
                   pd.get_dummies(predictions.fold,drop_first=True,dtype=float).values])
def residual(v):
    a=rankdata(v)
    return a-Z@np.linalg.lstsq(Z,a,rcond=None)[0]
adjusted_r=np.corrcoef(residual(div.entropy300),residual(div.sd_200))[0,1]
print('Adjusted rank correlation:',round(adjusted_r,3))

# Can an entropy–variation link emerge even when the clinical labels are random?
# Evaluate each permuted model on exactly the same 20 x 100 draws per donor.
refit_sd=np.zeros((len(ids),P))
for j,(_,test) in enumerate(origfolds):
    W=np.array(null_weights[j]).T
    for i in test:
        blocks=np.vstack(disjoint_draws[i])
        scores=expit(blocks@W[:-1]+W[-1]).reshape(20,R,P)
        refit_sd[i]=scores.std(axis=1,ddof=1).mean(axis=0)
null_r=rankdata(refit_sd,axis=0)
null_r-=null_r.mean(0)
h=rankdata(div.entropy300)
h-=h.mean()
null_rho=(h@null_r)/(np.linalg.norm(h)*np.linalg.norm(null_r,axis=0))
observed_rho=assoc.rho.iloc[0]
p_refit=(1+sum(np.abs(null_rho)>=abs(observed_rho)-1e-12))/(P+1)
save(pd.DataFrame({'permuted_LR_AUC':null,'entropy_SD_rho':null_rho}),'refit_null')
print('Observed rho',round(observed_rho,3),'• shuffled-label median',round(np.median(null_rho),3),
      '• absolute refit p',p_refit)

# High values indicate higher estimated uncertainty. No combination weights are trained.
def area_risk(errors,order):
    sorted_err=errors[order]
    return np.mean(np.cumsum(sorted_err)/np.arange(1,len(order)+1))
def u_eval(name):
    z=panel('primary',name,600).copy()
    z['confidence_gap']=1-2*abs(z['mean']-.5)
    z['diversity']=div.entropy300
    z['combined']=z[['confidence_gap','sd','diversity']].rank(pct=True).mean(axis=1)
    e=z.error.to_numpy()
    k=len(z)
    allrows=[]; curves=[]
    for key in ['confidence_gap','sd','diversity','combined','random']:
        if key=='random':
            orders=np.argsort(rng(272).random((B,k)),axis=1)
            scores=e[orders].cumsum(1)/np.arange(1,k+1)
            risk=np.full(k,e.mean(),dtype=float)
            auc,low,high=.5,np.nan,np.nan
        else:
            u=z[key].to_numpy()
            auc=roc_auc_score(e,u)
            low,high=boot_auc(e,u)
            # Average over random ordering of any tied uncertainty values.
            orders=np.lexsort((rng(282).random((200,k)),np.tile(u,(200,1))),axis=1)
            risk=(e[orders].cumsum(1)/np.arange(1,k+1)).mean(0)
        allrows.append([name,key,auc,low,high,risk.mean()])
        for i,v in enumerate(risk,1):
            curves.append([name,key,i,i/k,v,1-v])
    save(z.rename_axis('patient').reset_index(),'uncertainty_'+name)
    return allrows,curves,z
urows=[];rrows=[]
for name in ['LR','RF']:
    a,b,z=u_eval(name)
    if name=='LR':primary_u=z
    urows+=a;rrows+=b
uncert=pd.DataFrame(urows,columns=['model','method','error_auroc','lo','hi','AURC'])
curves=pd.DataFrame(rrows,columns=['model','method','retained','coverage','risk','accuracy'])
selected=[]
for frac in [1,.9,.8,.7,.6,.5]:
    selected.append(curves[curves.retained==int(np.floor(frac*len(y)+.5))].assign(target=frac))
coverage=pd.concat(selected)
save(uncert,'uncertainty_metrics')
save(curves,'risk_coverage')
save(coverage,'retention_points')
preview(uncert)
# Paired stratified bootstrap for change in error detection AUC. Fixed ranks and errors.
err=primary_u.error.to_numpy()
I,J=np.where(err==1)[0],np.where(err==0)[0]
a=rng(300).choice(I,size=(B,len(I),1))
b=rng(301).choice(J,size=(B,1,len(J)))
def boot_pair(v):
    u=v.to_numpy()
    return ((u[a]>u[b])+.5*(u[a]==u[b])).mean((1,2))
diff=boot_pair(primary_u.combined)-boot_pair(primary_u.confidence_gap)
delta_auc=roc_auc_score(err,primary_u.combined)-roc_auc_score(err,primary_u.confidence_gap)
print('Combined minus confidence error AUROC:',round(delta_auc,3), 'interval',ci(diff).round(3))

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

from scipy.stats import norm as normal
from scipy.special import logit
# Reconstruct the coefficient applied to each individual cell after fold-specific scaling.
theory=[]
for fold,(est,te) in fitted['primary','LR'].items():
    sc,lr=est.steps[0][1],est.steps[1][1]
    weights=lr.coef_[0]/sc.scale_
    offset=lr.intercept_[0]-weights@sc.mean_
    for i in te:
        N=int(M[i].sum())
        w0=X[i]@weights
        eta=offset+w0
        sigma2=X[i]@((weights-w0)**2)
        prob=expit(eta)
        np.testing.assert_allclose(prob,predictions.primary_LR.iloc[i])
        for n in SIZES:
            if n>N:continue
            V=sigma2*(N-n)/(n*(N-1))
            slope=prob*(1-prob)
            p=draws.loc[(draws.pool=='primary') & (draws.patient==ids[i]) & (draws.cells==n),'LR'].values
            assert len(p)==R and np.all((p>0)&(p<1))
            bound=V/(V+eta**2) if V+eta**2 else 1.
            theory.append(dict(patient=ids[i],cells=n,pool=N,logit_full=eta,p_full=prob,
                predicted_logit_sd=np.sqrt(V),observed_logit_sd=logit(p).std(ddof=1),
                upper_bound_probability_sd=np.sqrt(V)/4,approx_probability_sd=np.sqrt(V)*slope,
                observed_probability_sd=p.std(ddof=1),cantelli_flip_bound=bound,
                normal_approx_flip=normal.cdf(-abs(eta)/np.sqrt(V)),observed_flip=((p>=.5)!=(eta>=0)).mean(),
                variance_without_correction=sigma2/n))
theory=pd.DataFrame(theory)
theory['logit_ratio']=theory.observed_logit_sd/theory.predicted_logit_sd
theory['abs_delta_error']=abs(theory.observed_probability_sd-theory.approx_probability_sd)
save(theory,'theory_patient')
math_summary=theory.groupby('cells',as_index=False).agg(patients=('patient','size'),
    exact_sd=('predicted_logit_sd','mean'),empirical_sd=('observed_logit_sd','mean'),
    median_ratio=('logit_ratio','median'),probability_sd_MAE=('abs_delta_error','mean'),
    mean_flip=('observed_flip','mean'),approx_flip=('normal_approx_flip','mean'),bound=('cantelli_flip_bound','mean'))
save(math_summary,'theory_sizes')
preview(math_summary)
print('Across matched patient–size combinations, median empirical/exact logit SD:',round(theory.logit_ratio.median(),4))
# Planning, not a retrospective significance test. Normal approximation (two-sided, independent donors).
from math import ceil
plan=[]
for rho in [.20,.25,.30,.35,.40]:
    for alpha in [.05,.0125]:
        n=ceil(3+((normal.ppf(1-alpha/2)+normal.ppf(.80))/np.arctanh(rho))**2)
        plan.append([rho,alpha,n,ceil(n*59/35)])
planning=pd.DataFrame(plan,columns=['correlation','two_sided_alpha','evaluable_for_80pct_power','screen_if_35_of_59_eligible'])
save(planning,'sample_size')
paired_targets=[]
for sigma in [.20,.25,.30]:
    for change in [.05,.10]:
        n=ceil(((normal.ppf(.975)+normal.ppf(.80))*sigma/change)**2)
        paired_targets.append([sigma,change,n,ceil(n*59/35)])
paired_plan=pd.DataFrame(paired_targets,columns=['assumed_paired_SD','difference','evaluable_for_80pct_power','screen_if_35_of_59_eligible'])
save(paired_plan,'paired_sample_size')
preview(planning)
preview(paired_plan)

from scipy.stats import beta
# Sensitivity to the empirical paired standard deviation. Fold training uncertainty is excluded.
observed_plans=[]
for alg in ['LR','RF']:
    change=panel('primary',alg,1500).single_accuracy-panel('primary',alg,50).single_accuracy
    sd_paired=change.std(ddof=1)
    needed=ceil(((normal.ppf(.975)+normal.ppf(.8))*sd_paired/.05)**2)
    observed_plans.append([alg,sd_paired,needed,ceil(needed*59/35)])
pilots=pd.DataFrame(observed_plans,columns=['model','paired_SD','evaluable_5pp','screen_if_35_of_59_eligible'])
save(pilots,'paired_pilot_sensitivity')
preview(pilots)
# Worst-case total width across every possible number of correct predictions.
def max_width(n):
    k=np.arange(n+1)
    l=np.zeros(n+1); u=np.ones(n+1)
    l[1:]=beta.ppf(.025,k[1:],n-k[1:]+1)
    u[:-1]=beta.ppf(.975,k[:-1]+1,n-k[:-1])
    return max(u-l)
precise=[]
for size in range(1,1001):
    width=max_width(size)
    target=[.20,.15,.10][len(precise)]
    if width<=target:
        precise.append([target,size,width])
        if len(precise)==3:break
precision_plan=pd.DataFrame(precise,columns=['target_total_width','independent_patients','worst_exact_width'])
save(precision_plan,'external_precision')
preview(precision_plan)

# A sufficient depth for SD <= .05 and probability of disagreeing with the full-pool call <= .05.
# Conditional on the observed cell pool and the fixed model. No clinical accuracy guarantee.
guarantees=[]
for patient,t in theory.groupby('patient'):
    first=t.iloc[0]; N=int(first.pool)
    var_cell=first.variance_without_correction*first.cells
    margin=abs(first.logit_full)
    limit=min(16*.05**2,margin**2*.05/.95)
    safe_n=N if limit==0 else max(1,int(np.ceil(N*var_cell/(var_cell+(N-1)*limit))))
    safe_n=min(N,safe_n)
    Vsafe=var_cell*(N-safe_n)/(safe_n*(N-1))
    assert Vsafe<=limit+1e-10
    i=np.flatnonzero(ids==patient)[0]
    model=fitted['primary','LR'][int(predictions.fold.iloc[i])-1][0]
    newscore=model.predict_proba(draw(rng(509,i),M[i],safe_n,1000)/safe_n)[:,1]
    guarantees.append(dict(patient=patient,pool=N,abs_margin=margin,sufficient_n=safe_n,
                        fraction_needed=safe_n/N,observed_sd=newscore.std(ddof=1),
                        observed_disagreement=((newscore>=.5)!=(first.p_full>=.5)).mean(),
                        full_correct=(first.p_full>=.5)==y[i]))
bounds=pd.DataFrame(guarantees)
save(bounds,'conditional_bound')
preview(bounds[['sufficient_n','fraction_needed','observed_sd','observed_disagreement']].describe())
# Patient-level spread of the approximation error. Decisions can be stable while wrong.
print('Sufficient at or below 600 cells:',sum(bounds.sufficient_n<=600))
print('Sufficient at or below 1,500 cells:',sum(bounds.sufficient_n<=1500))
print('Full-pool errors:',sum(~bounds.full_correct))

# Prespecified for this sensitivity analysis after seeing the original results.
from sklearn.linear_model import Ridge
def group6(s):
    return s[:3]+('_cycling' if 'cycling' in s.lower() else '_memory' if 'memory' in s.lower() else '_other')
label26=inputs['counts'].columns[1:].tolist()
groups=sorted(set(map(group6,label26)))
G6=np.array([[int(group6(t)==g) for g in groups] for t in label26])
assert G6.shape==(26,6) and np.all(G6.sum(1)==1)
save(pd.DataFrame({'cluster':label26,'group':list(map(group6,label26))}),'six_groups')
def logistic_fit(Z,u,pen,reg):
    if pen=='L2' and reg==.05:return fit_model('LR',Z,u,SEED)
    # SAGA leaves the intercept unpenalized. Support old and new sklearn APIs.
    opt=({'l1_ratio':1. if pen=='L1' else 0.} if tuple(map(int,sklearn.__version__.split('.')[:2]))>=(1,8)
         else {'penalty':pen.lower()})
    est=make_pipeline(StandardScaler(),LogisticRegression(C=reg,solver='saga',random_state=SEED,
                         tol=1e-6,max_iter=20000,**opt)).fit(Z,u)
    # With every slope zero the unpenalized intercept has a known optimum.
    last=est.steps[1][1]
    if np.count_nonzero(last.coef_)==0:
        last.intercept_[0]=np.log(u.sum()/(len(u)-u.sum()))
    return est
def three_bin_brier(q):
    # Exact finite prediction error identity, then a separate binned calibration decomposition.
    yt=np.broadcast_to(y[:,None],q.shape)
    base=y.mean()*(1-y.mean())
    vals={'brier':np.mean((q-yt)**2),'sampling':q.var(axis=1).mean(),
          'mean_score_error':np.mean((q.mean(1)-y)**2),'uncertainty':base}
    rel=res=0.
    ix=np.digitize(q,[1/3,2/3])
    for k in np.unique(ix):
        m=ix==k
        rel+=m.mean()*(q[m].mean()-yt[m].mean())**2
        res+=m.mean()*(yt[m].mean()-y.mean())**2
    vals.update(reliability=rel,resolution=res,raw_minus_binned=vals['brier']-(base+rel-res))
    assert np.isclose(vals['brier'],vals['sampling']+vals['mean_score_error'])
    return vals
def audit_depth():
    depth=SIZES[:SIZES.index(1500)+1]
    # Aggregate the same original draws for all six-feature fits.
    Z={n:np.stack([draw(rng(105,i,n),M[i],n)/n for i in range(len(y))]) for n in depth}
    summaries=[]; per_patient=[]; curves=[]; split_rows=[]; paired=[]; arrays={}
    for dim,H in [(26,np.eye(26)),(6,G6)]:
        A=X@H
        for pen,reg in [('L2',.05),('L2',.2),('L1',.05),('L1',.2),('L1',1.)]:
            tag=f'{dim}-{pen}-{reg:g}'
            prob=np.zeros(len(y)); v=np.zeros(len(y)); coefs=[]
            q={n:np.zeros((len(y),R)) for n in depth}
            for j,(train,test) in enumerate(folds(y)):
                est=logistic_fit(A[train],y[train],pen,reg)
                sc,model=est.steps[0][1],est.steps[1][1]
                w=H@(model.coef_[0]/sc.scale_)
                coefs.append(np.count_nonzero(model.coef_))
                prob[test]=est.predict_proba(A[test])[:,1]
                v[test]=np.sum(X[test]*(w[None,:]-(X[test]@w)[:,None])**2,axis=1)
                for n in depth:
                    q[n][test]=est.predict_proba(Z[n][test].reshape(-1,26)@H)[:,1].reshape(-1,R)
            if tag=='26-L2-0.05':
                np.testing.assert_allclose(prob,predictions.primary_LR)
                for n in depth:np.testing.assert_allclose(q[n].std(axis=1,ddof=1),panel('primary','LR',n).sd,atol=1e-10)
            for n in depth:
                N=M.sum(1)
                curves.append(dict(majority=20/35,spec=tag,cells=n,mean_v=v.mean(),mean_logit_sd=np.sqrt(v*(N-n)/(n*(N-1))).mean(),
                    score_sd=q[n].std(1,ddof=1).mean(),accuracy=((q[n]>=.5)==y[:,None]).mean(),
                    agreement=((q[n]>=.5)==(prob[:,None]>=.5)).mean(),**three_bin_brier(q[n])))
            err=((q[600].mean(1)>=.5)!=y).astype(int)
            proximity=1-2*abs(q[600].mean(1)-.5)
            lo,hi=boot_auc(err,proximity)
            stable=(q[1500].std(1,ddof=1)<.05)&(((q[1500]>=.5)==(prob[:,None]>=.5)).mean(1)>=.95)
            wrong=(q[1500].mean(1)>=.5)!=y
            delta=(((q[1500]>=.5)==y[:,None]).mean(1)-((q[50]>=.5)==y[:,None]).mean(1))
            change,l,h=paired_ci(delta)
            summaries.append(dict(spec=tag,features=dim,penalty=pen,C=reg,avg_nonzero=np.mean(coefs),mean_v=v.mean(),
                median_v=np.median(v),**summary(y,prob),error_auc=roc_auc_score(err,proximity),err_lo=lo,err_hi=hi,
                stable=stable.sum(),stable_wrong=wrong[stable].sum(),unstable_wrong=wrong[~stable].sum(),
                acc_change=change,change_lo=l,change_hi=h))
            for i,don in enumerate(ids):
                per_patient.append(dict(spec=tag,patient=don,CR=y[i],full=prob[i],v=v[i],error600=err[i],
                    proximity600=proximity[i],stable1500=stable[i],wrong1500=wrong[i],accuracy_change=delta[i]))
            arrays[tag]=(prob,v,q)
            # Same 20 dependent partitions for robustness. No tuning or winner selection.
            if pen=='L2' and reg==.05:
                for k in range(20):
                    pred=np.zeros(len(y))
                    for tr,te in folds(y,SEED+k):
                        pred[te]=logistic_fit(A[tr],y[tr],pen,reg).predict_proba(A[te])[:,1]
                    split_rows.append(dict(spec=tag,split=k,**metrics(y,pred)))
    p0,v0,q0=arrays['26-L2-0.05'];p1,v1,q1=arrays['6-L2-0.05']
    for metric,values in [('v',v1-v0),('full_accuracy',((p1>=.5)==y)*1.-((p0>=.5)==y)),
                          ('full_brier',(p1-y)**2-(p0-y)**2)]:
        paired.append([metric,*paired_ci(values)])
    for n in [50,600,1500]:
        paired.append([f'sd_{n}',*paired_ci(q1[n].std(1,ddof=1)-q0[n].std(1,ddof=1))])
    # Brier components for the real forest as well.
    for n in depth:
        t=draws.query("pool=='primary' and cells==@n").pivot(index='patient',columns='repeat',values='RF').loc[ids].to_numpy()
        curves.append(dict(majority=20/35,spec='26-RF',cells=n,score_sd=t.std(1,ddof=1).mean(),accuracy=((t>=.5)==y[:,None]).mean(),
                           agreement=((t>=.5)==(predictions.primary_RF.to_numpy()[:,None]>=.5)).mean(),**three_bin_brier(t)))
    return (pd.DataFrame(summaries),pd.DataFrame(per_patient),pd.DataFrame(curves),pd.DataFrame(split_rows),
            pd.DataFrame(paired,columns=['six_minus_26','delta','lo','hi']))
refits,refit_people,refit_curves,refit_splits,refit_paired=audit_depth()
for t,file in zip([refits,refit_people,refit_curves,refit_splits,refit_paired],
                  ['reduced_models','reduced_patients','reduced_depth','reduced_splits','reduced_paired']):save(t,file)
preview(refits[['spec','avg_nonzero','mean_v','majority','accuracy','auroc','auc_lo','auc_hi','error_auc','err_lo','err_hi']])
preview(refit_paired)
preview(refit_curves.query("spec in ['26-L2-0.05','6-L2-0.05','26-RF'] and cells in [50,1500]"))
extreme_count=int((abs(null_rho)>=abs(observed_rho)-1e-12).sum())
p_abs=(1+extreme_count)/(1+len(null_rho))
print('Absolute statistic under shuffled clinical outcomes',extreme_count,'of',len(null_rho),'plus-one p',p_abs)

# A tree ensemble is piecewise constant. Fit one local affine surrogate per held-out patient.
# Independent calibration draws at 600 cells, then use the original 100 draws at each depth for testing.
def probe_forest():
    rows=[]
    for j,(forest,te) in fitted['primary','RF'].items():
        for i in te:
            p=X[i]; N=M[i].sum()
            train_x=draw(rng(940,i),M[i],600,500)/600
            train_y=forest.predict_proba(train_x)[:,1]
            reg=Ridge(alpha=1e-6).fit(train_x,train_y)
            v=p@((reg.coef_-p@reg.coef_)**2)
            for n in SIZES:
                if n>N:continue
                z=draw(rng(105,i,n),M[i],n)/n
                scores=draws.loc[(draws.pool=='primary')&(draws.patient==ids[i])&(draws.cells==n),'RF'].to_numpy()
                if n==600:np.testing.assert_allclose(scores,forest.predict_proba(z)[:,1])
                exact_factor=(N-n)/(n*(N-1))
                projected=np.sqrt(v*exact_factor)
                empir=scores.std(ddof=1)
                scaled=train_y.std(ddof=1)*np.sqrt(exact_factor*600*(N-1)/(N-600))
                rows.append(dict(patient=ids[i],cells=n,observed=empir,linear=projected,scaled=scaled,
                    abs_linear=abs(projected-empir),abs_scaled=abs(scaled-empir),
                    within20=abs(projected-empir)<=.2*empir,
                    linear_sd_on_test=reg.predict(z).std(ddof=1),
                    pred_rmse=np.sqrt(np.mean((scores-reg.predict(z))**2))))
    t=pd.DataFrame(rows)
    g=t.groupby('cells',as_index=False).agg(n=('patient','size'),observed=('observed','mean'),
        linear=('linear','mean'),scaled=('scaled','mean'),mae_linear=('abs_linear','mean'),
        mae_scaled=('abs_scaled','mean'),within20=('within20','mean'))
    return t,g
rf_local,rf_curve=probe_forest()
assert len(rf_local)==314
save(rf_local,'forest_surrogate_patient')
save(rf_curve,'forest_surrogate_depth')
preview(rf_curve)
print('Within 20% of measured RF SD:',rf_local.within20.sum(),'of',len(rf_local))


def positive_score(est, A):
    # The clinical endpoint is complete response. Check column order against the actual model.
    assert list(est.classes_)==[0,1]
    p=est.predict_proba(A)
    assert np.allclose(p.sum(1),1)
    return p[:,list(est.classes_).index(1)]


def response_scores(Z,u,seed):
    return {'LR26':oof(Z,u,'LR',seed),'LR6':oof(Z@G6,u,'LR',seed),'RF26':oof(Z,u,'RF',seed)}
def learning():
    rows=[]; details=[]
    for k in range(20):
        g=rng(351,k)
        pos=g.permutation(np.where(y==1)[0])
        neg=g.permutation(np.where(y==0)[0])
        for N,npos in [(10,5),(15,6),(20,9),(25,11),(30,13),(35,15)]:
            use=np.sort(np.r_[pos[:npos],neg[:N-npos]])
            for key,p in response_scores(X[use],y[use],SEED+k).items():
                rows.append(dict(patients=N,training=4*N//5,positive=npos,partition=k,model=key,**metrics(y[use],p)))
                details.extend(zip([N]*N,[k]*N,[key]*N,ids[use],y[use],p))
    tab=pd.DataFrame(rows)
    save(tab,'learning_partitions')
    save(pd.DataFrame(details,columns=['patients','partition','model','patient','CR','probability']),'learning_scores')
    agg=tab.groupby(['patients','training','positive','model'])[['majority','accuracy','auroc','average_precision']].agg(['mean','std','min','max','var'])
    agg.columns=['_'.join(v) for v in agg.columns]
    agg=agg.reset_index()
    save(agg,'patient_learning')
    preview(agg[agg.patients==35].filter(regex='model|mean|std'))
    fig,a,b=pair()
    for key,color in zip(['LR26','LR6','RF26'],[navy,teal,red]):
        t=agg[agg.model==key]
        for ax,s in [(a,'auroc'),(b,'accuracy')]:
            m=t[s+'_mean'].values;d=t[s+'_std'].values
            ax.plot(t.patients,m,'o-',color=color,label=key)
            ax.fill_between(t.patients.values,m-d,m+d,color=color,alpha=.09)
            ax.set(xticks=t.patients,xlabel='Patients in cross-validation',ylim=(.1,.9))
    a.axhline(.5,ls=':',color=gray)
    b.plot(t.patients,t.majority_mean,'--',color=gray,label='Majority')
    a.set_title('AUROC across 20 partitions');b.set_title('Accuracy and majority baseline')
    b.legend(ncol=4,fontsize=8,loc='upper center')
    finish(fig,'17_patient_learning')
learning()

def forest_cross():
    # Hold the training set constant and cross forests with the same count draws.
    rows=[];K=20
    for j,(tr,te) in enumerate(folds(y)):
        blocks=[]; index=[]
        for i in te:
            for n in SIZES+['95%','99%','full']:
                N=int(M[i].sum())
                m={'95%':int(.95*N),'99%':int(.99*N),'full':N}.get(n,n)
                if m>N:continue
                blocks.append(draw(rng(105,i,m),M[i],m)/m)
                index.append((i,str(n),m,N))
        A=np.vstack(blocks)
        scores=[]
        for k in range(K):
            model=fitted['primary','RF'][j][0] if k==0 else fit_model('RF',X[tr],y[tr],SEED+j+5*k)
            scores.append(model.predict_proba(A)[:,1].reshape(len(index),R))
        for (i,n,m,N),p in zip(index,np.stack(scores).transpose(1,0,2)):
            if n.isdigit():
                old=draws[(draws.pool=='primary')&(draws.patient==ids[i])&(draws.cells==m)]
                np.testing.assert_allclose(p[0],old.RF,atol=1e-12)
            cell=p.var(1).mean()
            seed=p.mean(1).var()
            total=p.var()
            assert np.isclose(cell+seed,total)
            free=p[rng(421,i,m).integers(K,size=R),np.arange(R)]
            rows.append(dict(patient=ids[i],depth=n,n=m,N=N,fixed_var=p[0].var(),mean_cell_var=cell,seed_mean_var=seed,
                total_var=total,free_var=free.var(),fixed_sd=p[0].std(),free_sd=free.std(),total_sd=p.std()))
    t=pd.DataFrame(rows)
    save(t,'forest_cross_patient')
    assert t.loc[t.depth=='full','fixed_var'].max()<1e-24
    a=t.groupby('depth',sort=False).agg(patients=('patient','size'),**{c:(c,'mean') for c in t.columns[4:]})
    save(a.reset_index(),'forest_cross')
    ix=rng(499).integers(len(ids),size=(B,len(ids)))
    slopes=[]
    fig,ax,br=pair()
    for key,color in [('fixed_sd',navy),('free_sd',red)]:
        x=np.array(SIZES[:-1])
        d=t.pivot(index='patient',columns='depth',values=key).loc[ids,list(map(str,x))].values
        boot=d[ix].mean(1)
        for slice_ in [slice(None),slice(0,4),slice(-4,None)]:
            l=np.log(x[slice_]);w=(l-l.mean())/sum((l-l.mean())**2)
            b=np.log(d.mean(0)[slice_])@w
            lo,hi=ci(np.log(boot[:,slice_])@w)
            slopes.append([key,x[slice_][0],x[slice_][-1],b,lo,hi])
        ax.loglog(x,d.mean(0),'o-',color=color,label=key.split('_')[0].capitalize()+' seed')
        ax.fill_between(x,*np.quantile(boot,[.025,.975],axis=0),color=color,alpha=.1)
    ax.loglog(x,a.fixed_sd.iloc[0]*(x/50)**(-.5),':',color=gray,label='Slope −0.5')
    from matplotlib.ticker import FuncFormatter,NullFormatter
    for axis in [ax.xaxis,ax.yaxis]:
        axis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'));axis.set_minor_formatter(NullFormatter())
    ax.set(xticks=[50,100,200,400,800,1500],yticks=[.01,.02,.03,.04,.06,.08],xlabel='Cells per draw',ylabel='Mean within-patient SD')
    ax.legend(fontsize=8);ax.set_title('Fixed and redrawn forest seeds')
    z=a.loc[['50','200','600','1500','95%','99%','full']]
    br.bar(z.index,z.mean_cell_var,color=teal,label='Cells within seed')
    br.bar(z.index,z.seed_mean_var,bottom=z.mean_cell_var,color=gold,label='Between seed means')
    br.set(xlabel='Cells or fraction of each pool',ylabel='Mean probability variance')
    br.legend(fontsize=8);br.set_title('Variance across 20 fitted forests')
    finish(fig,'18_forest_noise')
    s=pd.DataFrame(slopes,columns=['series','min_n','max_n','slope','lo','hi'])
    save(s,'forest_slopes')
    preview(s);preview(a[['patients','fixed_sd','free_sd','total_sd']])
forest_cross()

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
def new_clinical():
    rows=[];cc=[];out=[];tech=technical.set_index('patient').loc[ids]
    assert np.array_equal(tech.cells,M.sum(1))
    keep=cohort.pet_3m.ne('PR').values
    for name,ix,u in [('CR',np.ones(35,bool),y),('exclude_PR',keep,y[keep]),('CR_or_PR',np.ones(35,bool),yo)]:
        scores=response_scores(X[ix],u,SEED)
        cc.append(patient_contrast(u,scores['LR6'],scores['LR26'],name))
        for model,p in scores.items():
            rows.append(dict(endpoint=name,patients=len(u),response=u.sum(),model=model,spread=p.std(ddof=1),**summary(u,p)))
            if name!='CR':continue
            v=rankdata(p);v-=v.mean()
            g=rng(551)
            order=np.tile(np.arange(len(y)),(9999,1))
            for _,te in folds(y):order[:,te]=g.permuted(order[:,te],axis=1)
            for key in tech.columns:
                a=rankdata(tech[key]);a-=a.mean()
                den=np.linalg.norm(a)*np.linalg.norm(v)
                r=a@v/den
                pv=(1+sum(abs(a[order]@v/den)>=abs(r)-1e-12))/10000
                out.append([model,key,r,a@v/(a@a),pv])
    t=pd.DataFrame(out,columns=['model','covariate','rho','rank_slope','p'])
    t['holm12']=holm(t.p)
    save(tech.reset_index(),'technical_inputs');save(t,'technical_tests')
    save(pd.DataFrame(cc),'endpoint_differences');save(pd.DataFrame(rows),'endpoints')
    preview(t);preview(pd.DataFrame(rows)[['model','endpoint','patients','majority','accuracy','auroc','auc_lo','auc_hi','average_precision']])
    e=primary_u.error.to_numpy().astype(int)
    r=rankdata(primary_u.confidence_gap)
    def u_stat(v):return (v@r-e.sum()*(e.sum()+1)/2)/(sum(e)*sum(1-e))
    auc=u_stat(e)
    v=u_stat(rng(512).permuted(np.tile(e,(9999,1)),axis=1))
    vals=[['LR26_AUROC','upper',observed,sum(np.array(null)>=observed-1e-12),P],
          ['entropy','absolute',observed_rho,sum(abs(null_rho)>=abs(observed_rho)-1e-12),P],
          ['uncertainty_for_error','two-sided',auc,sum(abs(v-.5)>=abs(auc-.5)-1e-12),len(v)]]
    z=pd.DataFrame(vals,columns=['test','tail','value','extreme','draws'])
    z['p']=(1+z.extreme)/(1+z.draws)
    save(z,'test_register');preview(z)
new_clinical()

def calibration_audit():
    rows=[];bins=[]
    def collect(name,n,u,q):
        labels=np.broadcast_to(u[:,None],q.shape)
        un=u.mean()*(1-u.mean());rel=res=0.
        k=np.digitize(q,[1/3,2/3])
        for b in np.unique(k):
            m=k==b;f=q[m].mean();o=labels[m].mean()
            bins.append([name,n,b,len(u),m.any(1).sum(),m.sum(),m.mean(),f,o])
            rel+=m.mean()*(f-o)**2;res+=m.mean()*(o-u.mean())**2
        bs=np.mean((q-labels)**2)
        rows.append([name,n,len(u),max(u.mean(),1-u.mean()),bs,rel,res,un,res/un,bs-un-rel+res])
    for pool,count,seed in [('primary',M,105),('CAR_positive',MP,106)]:
        for n in SIZES+['full']:
            ix=np.where(count.sum(1)>=(1 if n=='full' else n))[0]
            Z=prop(count[ix])[:,None,:] if n=='full' else np.stack([draw(rng(seed,i,n),count[i],n)/n for i in ix])
            cfg=[(dim,pen,C) for dim in (26,6) for pen,C in [('L2',.05),('L2',.2),('L1',.05),('L1',.2),('L1',1.)]] if pool=='primary' else [(26,'L2',.05)]
            for dim,pen,C in cfg+[(26,'RF',0),(26,'Prior',0)]:
                H=G6 if dim==6 else np.eye(26)
                name=(str(dim)+'-'+pen+(f'-{C:g}' if C else ''))
                q=np.zeros(Z.shape[:2])
                for j,(tr,te) in enumerate(folds(y)):
                    sub=np.isin(ix,te)
                    if not sub.any():continue
                    if pen=='Prior':q[sub]=y[tr].mean();continue
                    model=fitted[pool,'RF'][j][0] if pen=='RF' else logistic_fit(prop(count[tr])@H,y[tr],pen,C)
                    q[sub]=positive_score(model,Z[sub].reshape(-1,26)@H).reshape(sub.sum(),-1)
                collect(name if pool=='primary' else 'CARpos_'+name,n,y[ix],q)
    tab=pd.DataFrame(rows,columns=['model','cells','patients','majority','brier','reliability','resolution','uncertainty','resolution_fraction','residual'])
    cal=pd.DataFrame(bins,columns=['model','cells','bin','patients','contributors','draws','weight','predicted','observed'])
    for v in refit_curves.itertuples():
        r=tab[(tab.model==v.spec)&(tab.cells==v.cells)].iloc[0]
        assert np.allclose([v.brier,v.reliability,v.resolution],[r.brier,r.reliability,r.resolution])
    save(tab,'brier_all');save(cal,'reliability_bins')
    fig,axes=plt.subplots(1,3,figsize=(11,3.6),layout='constrained')
    for ax,name,desc in zip(axes,['26-L2-0.05','6-L2-0.05','26-RF'],['Logistic • 26','Logistic • 6','Forest • 26']):
        ax.plot([0,1],[0,1],ls=':',color=gray)
        for n,color in [(50,navy),(1500,teal),('full',red)]:
            t=cal[(cal.model==name)&(cal.cells==n)]
            ax.plot(t.predicted,t.observed,'-',color=color,label=str(n))
            ax.scatter(t.predicted,t.observed,s=12+120*t.weight,edgecolor='white',color=color)
        ax.set(xlabel='Mean predicted CR',xlim=(-.04,1.04),ylim=(-.04,1.04),xticks=[0,.25,.5,.75,1])
        ax.set_title(desc)
    axes[0].set_ylabel('Observed fraction with CR')
    axes[2].legend(loc='upper left',fontsize=8)
    finish(fig,'20_reliability')
    preview(tab[tab.model.isin(['26-L2-0.05','6-L2-0.05','26-RF'])&tab.cells.isin([50,1500,'full'])])
calibration_audit()

def residual_forest():
    # Depth-specific partition. At full N the conditional distribution of draws degenerates.
    t=pd.read_csv(OUT/'forest_cross_patient.csv',dtype={'depth':str})
    residual=t.total_var-t.seed_mean_var
    np.testing.assert_allclose(residual,t.mean_cell_var,atol=1e-12)
    assert abs(residual[t.depth=='full']).max()<1e-12
    t['residual_cell_var']=np.where(t.depth=='full',0,residual.clip(lower=0))
    t['residual_cell_sd']=np.sqrt(t.residual_cell_var)
    t['seed_sd']=np.sqrt(t.seed_mean_var)
    t['seed_share']=t.seed_mean_var/t.total_var
    save(t,'rf_components_patient')
    g=rng(610)
    ix=g.integers(0,len(ids),(10000,len(ids)))
    records=[];pts=[]
    for d,z in t.groupby('depth',sort=False):
        z=z.set_index('patient').sort_index()
        a=z.residual_cell_sd.values;b=z.seed_sd.values
        j=ix if len(z)==35 else g.integers(0,len(z),(len(ix),len(z)))
        pts.append([d,len(z),a.mean(),*ci(a[j].mean(1)),b.mean(),*ci(b[j].mean(1)),z.total_sd.mean(),
                    z.residual_cell_var.mean(),z.seed_mean_var.mean(),z.total_var.mean(),z.seed_mean_var.mean()/z.total_var.mean()])
    tab=pd.DataFrame(pts,columns=['depth','n_patients','cell_sd','cell_lo','cell_hi','seed_sd','seed_lo','seed_hi','total_sd','cell_var','seed_var','total_var','share_of_mean_variance'])
    save(tab,'rf_components')
    x=np.array(SIZES[:-1])
    fig,a,b=pair()
    for col,title,color in [('total_sd','Combined',gray),('residual_cell_sd','Cells within forest',teal),('seed_sd','Forest means',gold),('fixed_sd','One fixed forest',navy)]:
        v=t.pivot(index='patient',columns='depth',values=col).loc[ids,list(map(str,x))].values
        if col!='fixed_sd':a.loglog(x,v.mean(0),'o-',color=color,label=title)
        for sl in [slice(None),slice(0,4),slice(-4,None)]:
            l=np.log(x[sl]);w=(l-l.mean())/sum((l-l.mean())**2)
            ybar=v.mean(0)[sl]
            boot=v[ix].mean(1)[:,sl]
            records.append([title,x[sl][0],x[sl][-1],np.log(ybar)@w,*ci(np.log(boot)@w)])
    slope=pd.DataFrame(records,columns=['component','from_n','to_n','log_sd_slope','lo','hi'])
    save(slope,'rf_component_slopes')
    from matplotlib.ticker import FuncFormatter,NullFormatter
    a.loglog(x,tab.cell_sd.iloc[0]*(x/50)**(-.5),':',color=red,label='Reference −0.5')
    for ax in [a.xaxis,a.yaxis]:
        ax.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'));ax.set_minor_formatter(NullFormatter())
    a.set(xticks=[50,100,200,400,800,1500],yticks=[.01,.02,.04,.06,.08],xlabel='Cells per draw',ylabel='Mean score SD')
    a.set_title('Sampling after separating seeds');a.legend(fontsize=8,ncol=2,loc='lower left');a.set_ylim(.006,.085)
    z=tab[tab.depth.isin(['50','200','600','1500','95%','99%','full'])]
    b.bar(z.depth,1-z.share_of_mean_variance,label='Cells within forest',color=teal)
    b.bar(z.depth,z.share_of_mean_variance,bottom=1-z.share_of_mean_variance,label='Forest means',color=gold)
    b.set_title('Fraction of combined variance');b.set(xlabel='Draw size or fraction of the observed pool',ylim=(0,1.18))
    b.legend(ncol=2,fontsize=8,loc='upper center')
    finish(fig,'22_noise_components')
    preview(slope);preview(tab[['depth','cell_sd','seed_sd','total_sd','share_of_mean_variance']])
residual_forest()

def technical_intervals():
    from scipy.stats import norm
    z=pd.read_csv(OUT/'technical_tests.csv')
    meta=technical.set_index('patient').loc[ids]
    g=rng(621)
    idx=np.hstack([g.choice(te,size=(10000,len(te))) for tr,te in folds(y)])
    scores=response_scores(X,y,SEED)
    def normrank(v):
        v=rankdata(v,axis=1)-18
        return v/np.linalg.norm(v,axis=1,keepdims=True)
    bounds=[]
    for row in z.itertuples():
        a=meta[row.covariate].values;b=scores[row.model]
        assert np.isclose(spearmanr(a,b)[0],row.rho)
        r=(normrank(a[idx])*normrank(b[idx])).sum(1)
        bounds.append(ci(r))
    z[['lo','hi']]=np.array(bounds)
    save(z,'technical_intervals')
    preview(z[['model','covariate','rho','lo','hi','p','holm12']])
    # Conditional design sensitivity under a Gaussian copula with continuous margins.
    # Compare the absolute Spearman statistic to permutations within each test fold.
    power=[];summary=[]
    for key,a in scores.items():
        g=rng(633)
        q=rankdata(a)
        assert len(np.unique(q))==35
        normal_score=norm.ppf((q-.5)/len(a))
        noise=g.normal(size=(3000,len(a)))
        v=q-18
        order=np.tile(v,(9999,1))
        for _,te in folds(y):order[:,te]=g.permuted(order[:,te],axis=1)
        order=order.astype('float32')
        for rho in [0,.35,.40,.45,.48,.49,.50,.51,.52,.53,.54,.55,.56,.58,.60,.61,.62,.63,.64,.65,.66,.67,.68,.69,.70,.71,.72,.75,.80]:
            r=2*np.sin(rho*np.pi/6)
            sims=(rankdata(r*normal_score+np.sqrt(1-r*r)*noise,axis=1)-18).astype('float32')
            obs=np.abs(sims@v)
            # Integer rank dot products are small enough to be exact in float32.
            p=np.concatenate([(1+(np.abs(sims[i:i+250]@order.T)>=obs[i:i+250,None]).sum(1))/10000
                               for i in range(0,len(sims),250)])
            power.append([key,rho,np.mean(p<=.05),np.mean(p<=.05/12)])
    curves=pd.DataFrame(power,columns=['model','copula_rho','nominal','bonferroni12'])
    def crossing(t,k):
        a=t[t[k]>=.8].index[0]
        v=t.loc[[a-1,a]]
        return np.interp(.8,v[k],v.copula_rho)
    for key,t in curves.groupby('model'):
        a=t[t.copula_rho==.35].iloc[0]
        summary.append([key,crossing(t,'nominal'),crossing(t,'bonferroni12'),a.nominal,a.bonferroni12])
    u=pd.DataFrame(summary,columns=['model','rho80_nominal','rho80_first_Holm','power35_nominal','power35_first_Holm'])
    save(curves,'technical_power_grid');save(u,'technical_power_summary');preview(u)
    fig,a,b=pair()
    for model,col,offset in [('LR26',navy,.17),('LR6',teal,0),('RF26',red,-.17)]:
        sub=z[z.model==model]
        a.errorbar(sub.rho,np.arange(4)+offset,xerr=[sub.rho-sub.lo,sub.hi-sub.rho],color=col,capsize=2,label=model,fmt='o')
    a.set(yticks=range(4),yticklabels=['UMIs','Genes','Mitochondrial %','Cells'],xlabel='Spearman correlation',xlim=(-.75,.75),ylim=(-1,3.5))
    a.axvline(0,ls=':',color=gray);a.legend(ncol=3,loc='lower center',fontsize=8)
    a.set_title('Score versus technical measurements')
    for k,col,title in [('nominal',navy,'Nominal 0.05'),('bonferroni12',teal,'First Holm cutoff')]:
        t=curves.groupby('copula_rho')[k].agg(['mean','min','max'])
        b.plot(t.index,t['mean'],color=col,label=title)
        b.fill_between(t.index.values,t['min'].values,t['max'].values,color=col,alpha=.18)
    b.axhline(.8,ls=':',color=gray);b.set(xlabel='Assumed population rank correlation',ylabel='Simulated power',xlim=(.35,.8),ylim=(0,1.03))
    b.legend(loc='lower right',fontsize=8);b.set_title('Sensitivity with 35 patients')
    finish(fig,'23_technical')
technical_intervals()
