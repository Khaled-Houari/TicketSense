import argparse,json
import joblib

def route(bundle,text):
    if not isinstance(text,str) or not text.strip() or len(text)>20000: raise ValueError('Expected a non-empty ticket of at most 20,000 characters')
    m=bundle['pipeline']; p=m.predict_proba([text])[0]
    idx=p.argmax(); confidence=float(p[idx])
    return {'suggested_category':str(m.classes_[idx]), 'model_score':confidence,
            'route':str(m.classes_[idx]) if confidence>=bundle['threshold'] else 'human_review'}

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('text'); ap.add_argument('--model',default='artifacts/model.joblib')
    args=ap.parse_args(); print(json.dumps(route(joblib.load(args.model),args.text),ensure_ascii=False,indent=2))
