"""Route Banking77 support requests with an abstention threshold."""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from study_support import REPORT, figure, report, save, snapshot, timed_load


SOURCE = "Source: Casanueva et al., Banking77 (PolyAI), official training and test files."


def normalize(text):
    return " ".join(text.casefold().split())


def load():
    train = pd.read_csv(snapshot("train.csv")).dropna()
    test = pd.read_csv(snapshot("test.csv")).dropna()
    if set(train.columns) != {"category", "text"} or set(test.columns) != {"category", "text"}:
        raise ValueError("The Banking77 schema changed.")
    for partition in (train, test):
        partition["key"] = partition.text.map(normalize)
    train = train.drop_duplicates("key")
    test = test[~test.key.isin(train.key)].drop_duplicates("key")
    if len(set(train.category)) != 77 or set(train.category) != set(test.category):
        raise ValueError("Intent support has changed.")
    return train.reset_index(drop=True), test.reset_index(drop=True)


def margin(scores):
    largest = np.partition(scores, -2, axis=1)[:, -2:]
    return largest[:, 1] - largest[:, 0]


def benchmark(train, test):
    fit, calibration = train_test_split(train, test_size=.2, random_state=117, stratify=train.category)
    features = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=35_000)),
    ])
    models = {
        "Majority": DummyClassifier(strategy="most_frequent"),
        "Word TF-IDF": make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2), LinearSVC(C=2, random_state=17)),
        "Word + character TF-IDF": make_pipeline(features, LinearSVC(C=2, random_state=17)),
    }
    validation, scored, runs = {}, {}, {}
    for name, fitted in models.items():
        fitted.fit(fit.text, fit.category)
        validation[name] = f1_score(calibration.category, fitted.predict(calibration.text), average="macro")
        scored[name] = fitted.predict(test.text)
        runs[name] = {"macro_f1": float(f1_score(test.category, scored[name], average="macro")),
                      "accuracy": float(accuracy_score(test.category, scored[name]))}
    chosen = max(("Word TF-IDF", "Word + character TF-IDF"), key=validation.get)
    fitted = models[chosen]
    val_margin = margin(fitted.decision_function(calibration.text))
    threshold = float(np.quantile(val_margin, .15))
    evaluation = test[["category"]].copy()
    evaluation["words"] = test.text.str.split().str.len()
    evaluation["prediction"] = scored[chosen]
    evaluation["correct"] = evaluation.category.eq(evaluation.prediction)
    evaluation["margin"] = margin(fitted.decision_function(test.text))
    accepted = evaluation.margin.ge(threshold)
    scored_intents = classification_report(evaluation.category, evaluation.prediction, output_dict=True, zero_division=0)
    intents = pd.DataFrame(scored_intents).T.drop(index=["accuracy", "macro avg", "weighted avg"])
    return evaluation, intents, {
        "model": chosen, "training_rows": len(fit), "validation_rows": len(calibration),
        "retained_official_test": len(test), "validation_macro_f1": validation, "models": runs,
        "validation_margin_threshold": threshold, "routed_coverage": float(accepted.mean()),
        "routed_accuracy": float(evaluation.loc[accepted, "correct"].mean()),
    }


def render(evaluation, intents, results):
    fig, ax = figure("Support intent routing on the official test partition", "Model", "Macro F1")
    pd.Series({key: value["macro_f1"] for key, value in results["models"].items()}).plot.bar(ax=ax, color="#16796b")
    ax.tick_params(axis="x", rotation=0)
    save(fig, "model-comparison", SOURCE)
    fig, ax = figure("Intent-level F1 distribution", "F1 score", "Number of intents")
    intents["f1-score"].plot.hist(ax=ax, bins=16, color="#16796b")
    save(fig, "intent-f1-distribution", SOURCE)
    fig, ax = figure("Most common intent mismatches", "Number of test cases", "")
    errors = evaluation[~evaluation.correct]
    pairs = errors.groupby(["category", "prediction"]).size().nlargest(10).sort_values()
    pairs.index = [f"{a.replace('_',' ')} → {b.replace('_',' ')}" for a, b in pairs.index]
    pairs.plot.barh(ax=ax, color="#9d664b")
    save(fig, "common-misroutes", SOURCE)
    fig, ax = figure("Routing trade-off across decision margin cutoffs", "Fraction of requests routed", "Accuracy on routed requests")
    cutoffs = np.unique(np.quantile(evaluation.margin, np.linspace(0, .95, 50)))
    points = []
    for cutoff in cutoffs:
        mask = evaluation.margin.ge(cutoff)
        points.append((float(mask.mean()), float(evaluation.loc[mask, "correct"].mean())))
    curve = pd.DataFrame(points, columns=["coverage", "accuracy"])
    ax.plot(curve.coverage, curve.accuracy, color="#16796b", label="Diagnostic holdout curve")
    ax.scatter([results["routed_coverage"]], [results["routed_accuracy"]], color="#a04c40", label="Validation cutoff")
    ax.legend()
    save(fig, "selective-routing", SOURCE)
    fig, ax = figure("Accuracy vs number of words in a request", "Number of words", "Correct classification fraction")
    lengths = pd.cut(evaluation.words, bins=[0, 5, 9, 13, 20, 1000])
    rows = evaluation.groupby(lengths, observed=True).correct.agg(["mean", "size"])
    rows["mean"].plot.bar(ax=ax, color="#16796b")
    ax.tick_params(axis="x", rotation=0)
    save(fig, "query-length-errors", SOURCE)
    fig, ax = figure("Decision margins for correct and wrong routes", "Top-two decision margin", "Number of requests")
    for found, group in evaluation.groupby("correct"):
        ax.hist(group.margin, bins=30, alpha=.57, label="Correct" if found else "Wrong")
    ax.axvline(results["validation_margin_threshold"], color="#7f372d", linestyle="--", label="Validation cutoff")
    ax.legend()
    save(fig, "margin-by-correctness", SOURCE)
    curve.to_csv(REPORT / "routing.csv", index=False, float_format="%.5f")
    intents.to_csv(REPORT / "intents.csv", float_format="%.5f", index_label="intent")


def run():
    training, test = timed_load(load)
    evaluation, intents, results = benchmark(training, test)
    render(evaluation, intents, results)
    report(results)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
