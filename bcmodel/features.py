"""Generic text structure: no phrase whitelist or test-example-specific rules."""
import math
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction import DictVectorizer


class TextStructureVectorizer(TransformerMixin, BaseEstimator):
    def _records(self, texts):
        for text in texts:
            size=len(text)
            record={'length':size/10, 'log_length':math.log1p(size),
                    'has_digit':float(any(c.isdigit() for c in text)),
                    'unique_ratio':len(set(text))/max(1,size)}
            # Boundary features preserve what the utterance starts/ends with,
            # unlike bag-of-ngrams, without hardcoding any specific phrases.
            for n in range(1,5):
                if size>=n:
                    record[f'prefix_{n}={text[:n]}']=1.
                    record[f'suffix_{n}={text[-n:]}']=1.
            yield record

    def fit(self, X, y=None):
        self.vectorizer_=DictVectorizer()
        self.vectorizer_.fit(list(self._records(X)))
        return self

    def transform(self, X):
        return self.vectorizer_.transform(list(self._records(X)))

    def get_feature_names_out(self, input_features=None):
        return self.vectorizer_.get_feature_names_out()

