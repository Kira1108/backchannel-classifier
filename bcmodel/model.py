"""Small supervised classifier; no pretrained model, GPU or external API."""
from pathlib import Path
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from .data import normalize


class BackchannelClassifier:
    def __init__(self, threshold: float = 0.5, seed: int = 42):
        self.threshold = threshold
        self.estimator = Pipeline([
            ('tfidf', TfidfVectorizer(analyzer='char', ngram_range=(1, 4),
                                     lowercase=False, sublinear_tf=True)),
            ('classifier', LogisticRegression(C=1.0, class_weight='balanced',
                                              max_iter=2000, random_state=seed)),
        ])

    def fit(self, texts, labels):
        self.estimator.fit([normalize(t) for t in texts], labels)
        return self

    def scores(self, texts):
        # These are model scores, not externally calibrated probabilities.
        return self.estimator.predict_proba([normalize(t) for t in texts])[:, 1]

    def predict(self, texts):
        clean = [normalize(t) for t in texts]
        result = self.scores(texts) >= self.threshold
        # Empty or entirely out-of-vocabulary input must not be silently ignored.
        vectors = self.estimator['tfidf'].transform(clean)
        result[vectors.getnnz(axis=1) == 0] = False
        return result.astype(int)

    def save(self, path: Path):
        joblib.dump({'estimator': self.estimator, 'threshold': self.threshold,
                     'format_version': 1, 'labels': {0:'interrupt', 1:'backchannel'}}, path, compress=3)

    @classmethod
    def load(cls, path: Path):
        # Load only trusted local model files: joblib uses pickle.
        bundle = joblib.load(path)
        if bundle['format_version'] == 2:
            from .model_v2 import BackchannelClassifierV2
            model = BackchannelClassifierV2(**bundle['config'], threshold=bundle['threshold'])
            model.estimator = bundle['estimator']
            return model
        if bundle['format_version'] != 1:
            raise ValueError('不支持的模型格式')
        model = cls(bundle['threshold'])
        model.estimator = bundle['estimator']
        return model

