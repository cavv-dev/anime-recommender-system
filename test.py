import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from recommender import Recommender


def generate_roc_plot(y_true, y_scores, filename):
    pos_prob = y_scores
    thresholds = np.arange(0.0, 1.1, 0.05)
    true_pos, false_pos = [0]*len(thresholds), [0]*len(thresholds)
    for pred, y in zip(pos_prob, y_true):
        for i, threshold in enumerate(thresholds):
            if pred >= threshold:
                if y == 1:
                    true_pos[i] += 1
                else:
                    false_pos[i] += 1
            else:
                break

    n_pos_test = (y_true == 1).sum()
    n_neg_test = (y_true == 0).sum()
    true_pos_rate = [tp / n_pos_test for tp in true_pos]
    false_pos_rate = [fp / n_neg_test for fp in false_pos]

    auc = roc_auc_score(y_true, y_scores)

    plt.figure()
    lw = 2
    plt.plot(false_pos_rate, true_pos_rate, color='darkorange', lw=lw, label="ROC curve (area = %0.2f)" % auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=lw, linestyle='--', label="Random probability")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"Receiver Operating Characteristic")
    plt.legend(loc='lower right')
    plt.savefig(filename)
    plt.close()


def evaluate(recommenders_dict, test_df, feature_df, roc_filename):
    y_true = []
    y_pred = []
    y_scores = []

    grouped_test = test_df.groupby('user_id')

    for user_id, group in grouped_test:
        rec = recommenders_dict[user_id]
        test_ids = group['entry_id'].values
        labels = group['liked'].values

        X_test = feature_df.loc[test_ids].values

        preds = rec.model.predict(X_test)
        probs = rec.model.predict_proba(X_test)[:, 1]

        y_true.extend(labels)
        y_pred.extend(preds)
        y_scores.extend(probs)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_scores = np.array(y_scores)

    generate_roc_plot(y_true, y_scores, roc_filename)

    print(f"Accuracy: {accuracy_score(y_true, y_pred)}")
    print(f"Precision: {precision_score(y_true, y_pred)}")
    print(f"Recall: {recall_score(y_true, y_pred)}")
    print(f"F1: {f1_score(y_true, y_pred)}")
    print(f"AUC: {roc_auc_score(y_true, y_scores)}")
    print(f"Confusion matrix:\n{confusion_matrix(y_true, y_pred, labels=[0, 1])}")


print("Loading data...")
anime_df = pd.read_csv('anime.csv')
anime_features = anime_df.set_index('entry_id')
ratings_df = pd.read_csv('ratings.csv')

print("Splitting train/test sets per user...")
train_list = []
test_list = []

for user_id, group in ratings_df.groupby('user_id'):
    tr, te = train_test_split(group, test_size=0.2, random_state=42, stratify=group['liked'])
    train_list.append(tr)
    test_list.append(te)

train_ratings = pd.concat(train_list)
test_ratings = pd.concat(test_list)

print(f"Training on {len(train_list)} users...")

normal_recommenders = {}
tuned_recommenders = {}

grouped_train = train_ratings.groupby('user_id')

for user_id, group in grouped_train:
    anime_ids = group['entry_id'].values
    liked = group['liked'].values

    rec_normal = Recommender(anime_features)
    rec_normal.train(anime_ids, liked, tuned=False)
    normal_recommenders[user_id] = rec_normal

    rec_tuned = Recommender(anime_features)
    rec_tuned.train(anime_ids, liked, tuned=True)
    tuned_recommenders[user_id] = rec_tuned

print('\n' + "Normal model" + '\n')
evaluate(normal_recommenders, test_ratings, anime_features, 'roc_normal.png')

print('\n' + "Tuned model" + '\n')
evaluate(tuned_recommenders, test_ratings, anime_features, 'roc_tuned.png')
