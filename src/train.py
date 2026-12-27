"""French text classification with family-level holdout and abstention."""
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, ConfusionMatrixDisplay
from sklearn.dummy import DummyClassifier

def build_model():
    return Pipeline([('features',FeatureUnion([
        ('word',TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,min_df=2)),
        ('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True,min_df=2))
    ])),('classifier',LogisticRegression(max_iter=1000,C=3))])

def check_splits(df):
    required={'text','label','template_id','split'}
    if not required<=set(df.columns): raise ValueError('Missing corpus columns')
    if df[list(required)].isna().any().any(): raise ValueError('Null corpus field')
    if set(df.split)!={'train','validation','test'}: raise ValueError('Invalid split labels')
    if df.groupby('template_id')['split'].nunique().gt(1).any(): raise ValueError('Template leak')
    if df.groupby('text')['split'].nunique().gt(1).any(): raise ValueError('Duplicate leak')
    if df.groupby('template_id').label.nunique().gt(1).any(): raise ValueError('Inconsistent template label')
    if df.text.duplicated().any(): raise ValueError('Duplicate text')
    if any(set(g.label)!=set(df.label) for _,g in df.groupby('split')): raise ValueError('Missing class in split')

def decide_threshold(y,probs,classes,target=.80,min_coverage=.20,min_score=.40):
    scores=probs.max(axis=1); pred=classes[probs.argmax(axis=1)]
    for t in sorted(set([min_score]+[float(v) for v in scores if v>=min_score])):
        keep=scores>=t
        if keep.mean()>=min_coverage and (pred[keep]==np.asarray(y)[keep]).mean()>=target:
            return float(t)
    return 1.01 # abstain on every sample if validation target not achieved

def train(df, out='reports', model_dir='artifacts'):
    check_splits(df)
    out,model_dir=Path(out),Path(model_dir); out.mkdir(exist_ok=True,parents=True); model_dir.mkdir(exist_ok=True,parents=True)
    tr,va,te=[df[df.split==s] for s in ('train','validation','test')]
    model=build_model().fit(tr.text,tr.label)
    dummy=DummyClassifier(strategy='most_frequent').fit(np.zeros((len(tr),1)),tr.label)
    t=decide_threshold(va.label,model.predict_proba(va.text),model.classes_)
    p=model.predict_proba(te.text); pred=model.classes_[p.argmax(axis=1)]; keep=p.max(axis=1)>=t
    report={'dataset':'synthetic, unseen template families', 'sizes':{s:int(len(x)) for s,x in zip(['train','validation','test'],[tr,va,te])},
        'baseline_macro_f1':float(f1_score(te.label,dummy.predict(np.zeros((len(te),1))),average='macro')),
        'validation_macro_f1':float(f1_score(va.label,model.predict(va.text),average='macro')),
        'test_macro_f1':float(f1_score(te.label,pred,average='macro')),
        'threshold':t,'validation_target_accuracy':.80,'validation_min_coverage':.20,'minimum_model_score':.40,'test_coverage':float(keep.mean()),
        'test_accuracy_accepted':float((pred[keep]==te.label.to_numpy()[keep]).mean()) if keep.any() else None,
        'per_class':classification_report(te.label,pred,output_dict=True,zero_division=0)}
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    fig,ax=plt.subplots(figsize=(8,6))
    ConfusionMatrixDisplay.from_predictions(te.label,pred,ax=ax,xticks_rotation=35,colorbar=False)
    fig.tight_layout(); fig.savefig(out/'confusion.png',dpi=150); plt.close(fig)
    joblib.dump({'pipeline':model,'threshold':t},model_dir/'model.joblib')
    return report

if __name__=='__main__':
    print(json.dumps(train(pd.read_csv('data/tickets.csv')),indent=2))
