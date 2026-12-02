from pathlib import Path
import joblib
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from .features import TextStructureVectorizer
from .data import normalize


class BackchannelClassifierV2:
    def __init__(self, C=1.0, structure=True, binary=False, threshold=.5, seed=42):
        self.config=dict(C=C,structure=structure,binary=binary,seed=seed)
        self.threshold=threshold
        self.estimator=Pipeline([
            ('features',FeatureUnion([
                ('char',TfidfVectorizer(analyzer='char',ngram_range=(1,4),lowercase=False,
                                       sublinear_tf=not binary,binary=binary)),
                *([('structure',TextStructureVectorizer())] if structure else []),
            ])),
            ('classifier',LogisticRegression(C=C,class_weight='balanced',max_iter=3000,random_state=seed)),
        ])

    def fit(self,texts,labels):
        self.estimator.fit([normalize(t) for t in texts],labels)
        return self

    def known(self,texts):
        char=dict(self.estimator['features'].transformer_list)['char']
        return char.transform([normalize(t) for t in texts]).getnnz(axis=1)>0

    def scores(self,texts):
        return self.estimator.predict_proba([normalize(t) for t in texts])[:,1]

    def predict(self,texts):
        return ((self.scores(texts)>=self.threshold)&self.known(texts)).astype(int)

    def save(self,path:Path):
        joblib.dump(dict(format_version=2,estimator=self.estimator,threshold=self.threshold,
                         config=self.config,labels={0:'interrupt',1:'backchannel'}),path,compress=3)

    @classmethod
    def load(cls,path:Path):
        bundle=joblib.load(path)
        if bundle['format_version']!=2:raise ValueError('不支持的模型版本')
        model=cls(**bundle['config'],threshold=bundle['threshold'])
        model.estimator=bundle['estimator']
        return model

