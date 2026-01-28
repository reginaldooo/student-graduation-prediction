from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from preprocessing import load_and_preprocess
from model_config import get_model_configs
from evaluate import evaluate_models


def main():
    X, y, feature_names = load_and_preprocess("data/raw/data_mahasiswa2.csv")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.3,
        stratify=y,
        random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model_configs = get_model_configs()

    best_models = {}

    for name, config in model_configs.items():
        print(f"Training {name}...")
        grid = GridSearchCV(
            estimator=config["pipeline"],
            param_grid=config["params"],
            cv=cv,
            scoring="accuracy",
            n_jobs=-1
        )
        grid.fit(X_train, y_train)
        best_models[name] = grid.best_estimator_
        print("Best Params:", grid.best_params_)

    # Evaluation & visualization
    evaluate_models(best_models, X_test, y_test, feature_names)

    return best_models, X_test, y_test


if __name__ == "__main__":
    main()
