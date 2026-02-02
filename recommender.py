import numpy as np
from sklearn.naive_bayes import BernoulliNB
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score


class Recommender:
    def __init__(self, feature_df):
        self.feature_df = feature_df
        self.model = None

    def train(self, entry_ids, liked_labels, tuned=False):
        valid_entry_ids = []
        valid_labels = []
        for eid, label in zip(entry_ids, liked_labels):
            if eid in self.feature_df.index:
                valid_entry_ids.append(eid)
                valid_labels.append(label)

        X = self.feature_df.loc[valid_entry_ids].values
        y = np.array(valid_labels)

        if not tuned:
            self.model = BernoulliNB(alpha=1.0, fit_prior=True)
            self.model.fit(X, y)
        else:
            self._train_tuned(X, y)

    def _train_tuned(self, X, y):
        k = 5
        smoothing_factor_option = [1, 2, 3, 4, 5, 6]
        fit_prior_option = [True, False]

        best_alpha = 1.0
        best_fit_prior = True
        best_score = -1.0

        skf = StratifiedKFold(n_splits=k)
        auc_record = {}

        for train_idx, val_idx in skf.split(X, y):
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]

            for alpha in smoothing_factor_option:
                for fit_prior in fit_prior_option:
                    clf_cv = BernoulliNB(alpha=alpha, fit_prior=fit_prior)
                    clf_cv.fit(X_train_fold, y_train_fold)

                    pos_prob = clf_cv.predict_proba(X_val_fold)[:, 1]
                    score = roc_auc_score(y_val_fold, pos_prob)

                    key = (alpha, fit_prior)
                    auc_record[key] = auc_record.get(key, 0.0) + score

        for (alpha, fit_prior), total_score in auc_record.items():
            if total_score > best_score:
                best_score = total_score
                best_alpha = alpha
                best_fit_prior = fit_prior

        self.model = BernoulliNB(alpha=best_alpha, fit_prior=best_fit_prior)
        self.model.fit(X, y)

    def get_recommendations(self):
        probs = self.model.predict_proba(self.feature_df.values)[:, 1]

        top_indices = np.argsort(probs)[::-1]

        recommendations = []
        for i in top_indices:
            recommendations.append(int(self.feature_df.index[i]))

        return recommendations
