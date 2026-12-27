import unittest
import pandas as pd
from src.generate import generate
from src.train import check_splits,build_model
from src.predict import route
class TestNLP(unittest.TestCase):
    def test_group_disjoint_and_unique(self):
        df=pd.DataFrame(generate(per_template=3))
        check_splits(df); self.assertFalse(df.text.duplicated().any())
    def test_predict(self):
        df=pd.DataFrame(generate(per_template=6)); tr=df[df.split=='train']
        m=build_model().fit(tr.text,tr.label)
        r=route({'pipeline':m,'threshold':1.01},'Je veux résilier mon contrat')
        self.assertEqual(r['route'],'human_review')
        self.assertTrue(0<=r['model_score']<=1)
    def test_empty(self):
        with self.assertRaises(ValueError): route({},' ')

    def test_leak_rejected(self):
        df=pd.DataFrame(generate(per_template=3))
        row=df.iloc[0].copy()
        row['split']='test' if row['split']!='test' else 'train'
        with self.assertRaises(ValueError):check_splits(pd.concat([df,pd.DataFrame([row])]))
    def test_new_template_splits(self):
        df=pd.DataFrame(generate(per_template=2))
        self.assertEqual(df.template_id.nunique(),72)
        self.assertEqual(set(df[df.split=='test'].template_id.str.rsplit('_',n=1).str[-1]),{'10','11'})
    def test_threshold_support(self):
        import numpy as np
        from src.train import decide_threshold
        y=np.array(['a','b','b','b','b'])
        p=np.array([[.99,.01],[.85,.15],[.8,.2],[.7,.3],[.6,.4]])
        self.assertEqual(decide_threshold(y,p,np.array(['a','b']),target=.8,min_coverage=.4),1.01)
