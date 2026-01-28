from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

def get_model_configs():
    return {
        'Random Forest': {
            'pipeline': Pipeline([
                ('smote', SMOTE(random_state=42)),
                ('model', RandomForestClassifier(random_state=42))
            ]),
            'params': {
                'model__n_estimators': [100, 200],
                'model__max_depth': [None, 10, 20],
                'model__min_samples_split': [2, 5]
            }
        },
        'SVM': {
            'pipeline': Pipeline([
                ('smote', SMOTE(random_state=42)),
                ('scaler', StandardScaler()),
                ('model', SVC(probability=True, random_state=42))
            ]),
            'params': {
                'model__C': [0.1, 1, 10],
                'model__kernel': ['rbf', 'linear']
            }
        },
        'KNN': {
            'pipeline': Pipeline([
                ('smote', SMOTE(random_state=42)),
                ('scaler', StandardScaler()),
                ('model', KNeighborsClassifier())
            ]),
            'params': {
                'model__n_neighbors': [3, 5, 7, 9],
                'model__weights': ['uniform', 'distance']
            }
        }
    }
