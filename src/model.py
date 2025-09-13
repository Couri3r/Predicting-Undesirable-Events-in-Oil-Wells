from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.svm import LinearSVC
from sklearn.linear_model import Perceptron
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import GridSearchCV
import pandas as pd
from pre_process_data import X_train, X_test, y_train, y_test


models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, solver="lbfgs", multi_class="multinomial"),
    'Linear SVC': LinearSVC(max_iter=10000, dual="auto"),
    'SGD Classifier': SGDClassifier(max_iter=1000, tol=1e-3),
    'Ridge Classifier': RidgeClassifier(),
    'Perceptron': Perceptron(max_iter=1000, tol=1e-3)
}

params = {
    'Logistic Regression': {
        'clf__C': [0.1, 1.0, 10.0]
    },
    'Linear SVC': {
        'clf__C': [0.1, 1.0, 10.0]
    },
    'SGD Classifier': {
        'clf__alpha': [0.0001, 0.001, 0.01],
        'clf__penalty': ['l1', 'l2']
    },
    'Ridge Classifier': {
        'clf__alpha': [0.1, 1.0, 10.0]
    },
    'Perceptron': {
        'clf__alpha': [0.0001, 0.001, 0.01],
        'clf__penalty': ['l1', 'l2']
    }
}

benchmark_results = {}

for model_name, model in models.items():
    print(f"--- Training and evaluating {model_name} ---")

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", model)
    ])

    grid_search = GridSearchCV(pipeline, params[model_name], cv=5, n_jobs=-1, scoring='accuracy')
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    y_pred = best_model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    benchmark_results[model_name] = {
        "Best Parameters": grid_search.best_params_,
        "Accuracy": accuracy,
        "Classification Report": report
    }



    print(f"Best parameters for {model_name}: {grid_search.best_params_}")
    print(f"Accuracy for {model_name}: {accuracy}")
    print(f"Classification Report for {model_name}:\n{classification_report(y_test, y_pred)}")
    print("-" * 50)

print("\n--- Benchmark Results ---")
for model_name, results in benchmark_results.items():
    print(f"\nModel: {model_name}")
    print(f"  Best Parameters: {results['Best Parameters']}")
    print(f"  Accuracy: {results['Accuracy']:.4f}")

results_df = pd.DataFrame({
    model: {
        'Accuracy': res['Accuracy'],
        'Precision (macro avg)': res['Classification Report']['macro avg']['precision'],
        'Recall (macro avg)': res['Classification Report']['macro avg']['recall'],
        'F1-score (macro avg)': res['Classification Report']['macro avg']['f1-score']
    } for model, res in benchmark_results.items()
}).T


print("\n--- Benchmark Comparison ---")
print(results_df)