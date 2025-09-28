import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def load_dataset():
    print("Loading Dermatology dataset from UCI repository...")
    dermatology = fetch_ucirepo(id=33)
    X = dermatology.data.features 
    y = dermatology.data.targets
    return X, y

def clean_data(X, y):
    print("Cleaning data...")
    df = pd.DataFrame(X)
    df['target'] = y
    print("Initial shape:", df.shape)
    df.replace('?', pd.NA, inplace=True)
    df.dropna(inplace=True)
    df = df.apply(pd.to_numeric)
    X_clean = df.drop(columns=['target'])
    y_clean = df['target']
    print("Cleaned shape:", df.shape)
    return X_clean, y_clean

def execute():
    model_name = input("Enter model name (KNN, SVM, NN): ").strip()
    model_name = model_name.upper()
    if model_name == "KNN":
        # return KNeighborsClassifier(n_neighbors=10, metric='manhattan', weights="distance")
        param_grid = {
                "n_neighbors": [3, 5, 7, 10, 15],
                "metric": ["euclidean", "manhattan", "minkowski"],
                "weights": ["uniform", "distance"]
            }
        grid = GridSearchCV(
            KNeighborsClassifier(),
            param_grid,
            cv=5,
            scoring="accuracy",
            n_jobs=-1
        )
        grid.fit(X_train, y_train)
        print("Best parameters found:", grid.best_params_)
        print("Best cross-validation score:", grid.best_score_)
        return grid.best_estimator_
    elif model_name == "SVM":
        return  SVC(kernel='linear', C=1.0)
        #return  SVC(kernel='poly', C=1.0)
    
    elif model_name == "NN":
        return MLPClassifier(hidden_layer_sizes=50, solver='adam')
    else:
        raise ValueError("Unsupported model name. Choose from 'KNN', 'SVM', or 'NN'.")


if __name__ == "__main__":
    X, y = load_dataset()
    X_clean, y_clean = clean_data(X, y)
    X_train, X_test, y_train, y_test = train_test_split(X_clean, y_clean, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)    

    while True:
        model = execute()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        print("Accuracy:", accuracy_score(y_test, y_pred))
        print("Classification Report:\n", classification_report(y_test, y_pred))
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

        again = input("Do you want to try another algorithm? (y/n): ").strip().lower()
        if again != 'y':
            break