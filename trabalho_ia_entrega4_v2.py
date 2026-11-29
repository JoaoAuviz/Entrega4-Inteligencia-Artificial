import pandas as pd, numpy as np, json, warnings, pickle
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate, cross_val_predict
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
from sklearn.base import clone
from scipy.stats import chi2

df=pd.read_csv('/home/claude/data/med.csv',sep=';'); y=(df.Result=='positive').astype(int)
X=df.drop(columns='Result'); X.columns=['Idade','Gênero','FC','PAS','PAD','Glicemia','CK-MB','Troponina']
m=(X.FC<30)|(X.FC>220); X.loc[m,'FC']=np.nan
m=(X.PAS<70)|(X.PAD>=X.PAS); X.loc[m,['PAS','PAD']]=np.nan
# variáveis derivadas (calculadas após limpeza; NaN propaga e é imputado)
X['PP']=X.PAS-X.PAD; X['PAM']=(X.PAS+2*X.PAD)/3; X['IC']=X.FC/X.PAS  # pressão de pulso, pressão arterial média, índice de choque
BIO=['CK-MB','Troponina']
SC={'A':['Idade','Gênero','FC','PAS','PAD','Glicemia','CK-MB','Troponina'],
    'B':['Idade','Gênero','FC','PAS','PAD','Glicemia'],
    'C':['Idade','Gênero','FC','PAS','PAD','Glicemia','PP','PAM','IC']}
def logt(A): return np.log1p(np.asarray(A,float))
def pipe(model,cols,scale=True,log=False):
    st=[('imp',SimpleImputer(strategy='median'))]
    if log:
        idx=[i for i,c in enumerate(cols) if c in BIO]
        if idx: st.append(('log',ColumnTransformer([('l',FunctionTransformer(logt),idx)],remainder='passthrough')))
    if scale: st.append(('sc',StandardScaler()))
    st.append(('clf',model)); return Pipeline(st)
MODELS={
 'Reg. Logística':(lambda c:pipe(LogisticRegression(class_weight='balanced',max_iter=5000,random_state=42),c,True,True),{'clf__C':[0.01,0.1,1,10,100]}),
 'kNN':(lambda c:pipe(KNeighborsClassifier(),c,True,True),{'clf__n_neighbors':[3,5,7,11,15,21],'clf__weights':['uniform','distance']}),
 'SVM (RBF)':(lambda c:pipe(SVC(kernel='rbf',class_weight='balanced',probability=True,random_state=42),c,True,True),{'clf__C':[0.1,1,10,100],'clf__gamma':['scale',0.01,0.1,1]}),
 'Árvore de Decisão':(lambda c:pipe(DecisionTreeClassifier(class_weight='balanced',random_state=42),c,False),{'clf__max_depth':[2,3,4,5,8,None],'clf__min_samples_leaf':[1,5,10,20],'clf__criterion':['gini','entropy']}),
 'Random Forest':(lambda c:pipe(RandomForestClassifier(class_weight='balanced',random_state=42),c,False),{'clf__n_estimators':[100,300,500],'clf__max_depth':[None,5,10],'clf__min_samples_leaf':[1,2,5],'clf__max_features':['sqrt','log2']}),
 'Gradient Boosting':(lambda c:pipe(HistGradientBoostingClassifier(class_weight='balanced',random_state=42),c,False),{'clf__learning_rate':[0.03,0.1,0.3],'clf__max_iter':[100,200],'clf__max_leaf_nodes':[7,15,31]}),
}
cv=StratifiedKFold(5,shuffle=True,random_state=42)
def boot(yt,yp,n=2000,seed=0):
    rng=np.random.default_rng(seed); yt=np.asarray(yt); yp=np.asarray(yp); a=[]
    for _ in range(n):
        i=rng.integers(0,len(yt),len(yt)); a.append(accuracy_score(yt[i],yp[i]))
    return [float(np.percentile(a,2.5)),float(np.percentile(a,97.5))]
res={}; store={}
Xtr0,Xte0,ytr,yte=train_test_split(X,y,test_size=0.2,random_state=42)
for scn,cols in SC.items():
    Xtr,Xte=Xtr0[cols],Xte0[cols]; res[scn]={}
    for name,(mk,grid) in MODELS.items():
        gs=GridSearchCV(mk(cols),grid,scoring='f1',cv=cv,n_jobs=-1); gs.fit(Xtr,ytr); p=gs.best_estimator_
        yp=p.predict(Xte); ps=p.predict_proba(Xte)[:,1]; tn,fp,fn,tp=confusion_matrix(yte,yp).ravel()
        cvr=cross_validate(clone(p),X[cols],y,cv=cv,scoring=['accuracy','recall','f1','roc_auc'])
        r=dict(acc=accuracy_score(yte,yp),prec=precision_score(yte,yp),rec=recall_score(yte,yp),f1=f1_score(yte,yp),auc=roc_auc_score(yte,ps),
               tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),ci=boot(yte,yp),best={k.replace('clf__',''):v for k,v in gs.best_params_.items()},
               cv={k:[float(cvr['test_'+k].mean()),float(cvr['test_'+k].std())] for k in ['accuracy','recall','f1','roc_auc']})
        res[scn][name]=r; fpr,tpr,_=roc_curve(yte,ps); store[(scn,name)]=dict(fpr=fpr,tpr=tpr,yp=yp,ps=ps,pipe=p)
        print(scn,name,round(r['acc'],3),round(r['rec'],3),round(r['f1'],3),round(r['auc'],3),'| cv f1',round(r['cv']['f1'][0],3),r['best'],flush=True)
# McNemar (cenário A): cada modelo vs Random Forest
def mcnemar(a,b,yt):
    ca=(a==yt); cb=(b==yt); n01=int((~ca&cb).sum()); n10=int((ca&~cb).sum())
    if n01+n10==0: return 1.0,n01,n10
    s=(abs(n01-n10)-1)**2/(n01+n10); return float(1-chi2.cdf(s,1)),n01,n10
res['mcnemar']={}
for scn in ['A','B','C']:
    ref='Random Forest' if scn=='A' else 'Gradient Boosting'
    res['mcnemar'][scn]={'ref':ref}
    for n in MODELS:
        if n!=ref: res['mcnemar'][scn][n]=mcnemar(store[(scn,n)]['yp'],store[(scn,ref)]['yp'],yte.values)
print(res['mcnemar'])
# Limiar orientado ao recall (cenário A): limiar escolhido com previsões fora-da-amostra no treino
thr={}
for n in ['Reg. Logística','kNN','SVM (RBF)','Random Forest','Gradient Boosting']:
    p=store[('A',n)]['pipe']; oof=cross_val_predict(clone(p),Xtr0[SC['A']],ytr,cv=cv,method='predict_proba')[:,1]
    best=None
    for t in np.arange(0.5,0.0,-0.01):
        if recall_score(ytr,(oof>=t).astype(int))>=0.99: best=float(t); break
    if best is None: best=0.01
    ps=store[('A',n)]['ps']; yp=(ps>=best).astype(int); tn,fp,fn,tp=confusion_matrix(yte,yp).ravel()
    thr[n]=dict(t=best,rec=recall_score(yte,yp),prec=precision_score(yte,yp),fp=int(fp),fn=int(fn),acc=accuracy_score(yte,yp))
    print('thr',n,thr[n])
res['thr']=thr
# regras da árvore rasa (profundidade 3) no treino
rules={}
for scn in ['A','B']:
    cols=SC[scn]; dt=pipe(DecisionTreeClassifier(max_depth=3,class_weight='balanced',random_state=42),cols,False).fit(Xtr0[cols],ytr)
    rules[scn]=export_text(dt.named_steps['clf'],feature_names=cols); 
    yp=dt.predict(Xte0[cols]); rules[scn+'_acc']=accuracy_score(yte,yp); rules[scn+'_rec']=recall_score(yte,yp)
    print(scn,rules[scn],rules[scn+'_acc'],rules[scn+'_rec'])
res['rules']=rules
# faixas de idade (cenário B): taxa de positivos
b=pd.cut(df.Age,[0,40,50,60,70,120]); res['age_rate']={str(k):float(v) for k,v in (df.Result=='positive').groupby(b).mean().items()}
res['age_n']={str(k):int(v) for k,v in b.value_counts().items()}
print(res['age_rate'])
json.dump(res,open('results2.json','w'),indent=1,default=float)
pickle.dump({k:{kk:vv for kk,vv in v.items() if kk!='pipe'} for k,v in store.items()},open('store2.pkl','wb'))
