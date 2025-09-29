import pandas as pd
import numpy as np
import sklearn.naive_bayes

pd.set_option('display.max_columns', None)

original_df = pd.read_csv('C:/Users/yoonw/Downloads/LOL Data - Sheet1.csv')
mapping = {'WIN': 1, 'LOSS': 0}
original_df['Result_numeric'] = original_df['Result'].map(mapping)
color_map = {'Red': 0, 'Blue': 1}
original_df['Side_numeric'] = original_df['Side'].map(color_map)

new_cols = ['Side_numeric', 'Kills', 'Gold (Thousands)', 'Dragons', 'Deaths', 'Result_numeric']
df = original_df[new_cols].copy()

training_percentage = 80
np_random = np.random.RandomState(seed=12345)
rand_unifs = np_random.uniform(0,1,size=df.shape[0])
division_threshold = np.percentile(rand_unifs, training_percentage)

train_indicator = rand_unifs < division_threshold
train_dataframe = df[train_indicator].reset_index(drop=True)

eval_indicator = rand_unifs >= division_threshold
eval_dataframe = df[eval_indicator].reset_index(drop=True)

label_col = 'Result_numeric'
train_features = train_dataframe.loc[:, train_dataframe.columns != label_col].values
train_labels = train_dataframe[label_col].values

eval_features = eval_dataframe.loc[:, eval_dataframe.columns != label_col].values
eval_labels = eval_dataframe[label_col].values


def TruePositives(predictions, labels):
    tp = np.sum(np.logical_and(predictions == 1, labels == 1))

    return tp


def FalsePositives(predictions, labels):
    fp = np.sum(np.logical_and(predictions == 1, labels == 0))

    return fp


def TrueNegatives(predictions, labels):
    tn = np.sum(np.logical_and(predictions == 0, labels == 0))

    return tn


def FalseNegatives(predictions, labels):
    fn = np.sum(np.logical_and(predictions == 0, labels == 1))

    return fn


def Accuracy(predictions, labels):
    tp = np.sum(np.logical_and(predictions == 1, labels == 1))
    tn = np.sum(np.logical_and(predictions == 0, labels == 0))
    fp = np.sum(np.logical_and(predictions == 1, labels == 0))
    fn = np.sum(np.logical_and(predictions == 0, labels == 1))
    accuracy = (tp + tn) / (tp + tn + fp + fn)

    return accuracy


def ErrorRate(predictions, labels):
    tp = np.sum(np.logical_and(predictions == 1, labels == 1))
    tn = np.sum(np.logical_and(predictions == 0, labels == 0))
    fp = np.sum(np.logical_and(predictions == 1, labels == 0))
    fn = np.sum(np.logical_and(predictions == 0, labels == 1))
    er = (fp + fn) / (fp + fn + tp + tn)

    return er


def Recall(predictions, labels):
    tp = np.sum(np.logical_and(predictions == 1, labels == 1))
    fn = np.sum(np.logical_and(predictions == 0, labels == 1))
    sensitivity = (tp) / (tp + fn)

    return sensitivity


def Precision(predictions, labels):
    tp = np.sum(np.logical_and(predictions == 1, labels == 1))
    fp = np.sum(np.logical_and(predictions == 1, labels == 0))
    precision = (tp) / (tp + fp)

    return precision


def F1Score(predictions, labels):
    tp = np.sum(np.logical_and(predictions == 1, labels == 1))
    fn = np.sum(np.logical_and(predictions == 0, labels == 1))
    fp = np.sum(np.logical_and(predictions == 1, labels == 0))
    recall = (tp) / (tp + fn)
    precision = (tp) / (tp + fp)
    f1_score = (2 * ((precision) * (recall))) / ((precision) + (recall))

    return f1_score

def PrintPerformanceMetrics(title, predictions, labels):
    tp = TruePositives(predictions, labels)
    fp = FalsePositives(predictions, labels)
    tn = TrueNegatives(predictions, labels)
    fn = FalseNegatives(predictions, labels)
    print(title)
    table = [['', 'Predicted 0', 'Predicted 1', ''], ['Actual 0', f'tn={tn}', f'fp={fp}', f'{tn+fp}'], ['Actual 1', f'fn={fn}', f'tp={tp}', f'{fn+tp}'], ['', f'{tn+fn}', f'{fp+tp}', f'n={tp+fp+tn+fn}']]
    print("\n{}\t\t|{}\t|{}".format(table[0][0], table[0][1], table[0][2]))
    print("{}\t|{}\t\t|{}".format(table[1][0], table[1][1], table[1][2]))
    print("{}\t|{}\t\t|{}\n".format(table[2][0], table[2][1], table[2][2]))

    print(f'Number of entries in set: {labels.size}')
    print(f'Accuracy: {Accuracy(predictions, labels)}')
    print(f'Error Rate: {ErrorRate(predictions, labels)}')
    print(f'Recall: {Recall(predictions, labels)}')
    print(f'Precision: {Precision(predictions, labels)}')
    print(f'F1 Score: {F1Score(predictions, labels)}')

model = sklearn.naive_bayes.GaussianNB()
model_trained = model.fit(train_features, train_labels)
model_train_pred = model_trained.predict(train_features)
model_eval_pred = model_trained.predict(eval_features)

# print("------------------------------------------------------------------------")
# PrintPerformanceMetrics('Model Training Data', model_train_pred, train_labels)
# print("------------------------------------------------------------------------")
# PrintPerformanceMetrics('Model Evaluation Data', model_eval_pred, eval_labels)
# print("------------------------------------------------------------------------")

example = np.array([[1, 10, 60, 2, 5]])
print("Predicted win:", model.predict(example))
print("Win probability:", model.predict_proba(example))