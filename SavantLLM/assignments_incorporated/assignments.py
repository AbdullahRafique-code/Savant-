"""Read the existing Savant classifiers without importing scripts that start fitting on import."""
from itertools import product
import json
from pathlib import Path
import random
import joblib
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
PREFIXES = {
    "computer_science": ("cs.", "cs", "cmp-lg"),
    "physics": ("astro-ph", "cond-mat", "gr-qc", "hep-ex", "hep-lat", "hep-ph",
                "hep-th", "math-ph", "nlin", "nucl-ex", "nucl-th", "physics", "quant-ph"),
    "mathematics": ("math.", "math", "alg-geom", "dg-ga", "funct-an", "q-alg"),
    "biology": ("q-bio.", "q-bio"),
}


# Mapping the arXiv category prefixes to our assignment classes
def map_domain(categories):
    if categories:
        primary = categories.split()[0].lower()
        return next((key for key, prefixes in PREFIXES.items() if primary.startswith(prefixes)), None)


# Comparing Multinomial and Bernoulli Naive Bayes on the same split
def train_bayes(limit=3000):
    # Follow the Savant assignment's title + abstract features and seeded 70/30 split.
    rows = {name: [] for name in PREFIXES}
    with (ROOT.parents[1]/"Datasets"/"arxiv-metadata-oai-snapshot.json").open(encoding="utf8") as f:
        for line in f:
            paper = json.loads(line)
            label = map_domain(paper.get("categories"))
            if label and len(rows[label]) < limit and paper.get("abstract"):
                rows[label].append(paper["title"] + " " + paper["abstract"])
                if all(len(v) == limit for v in rows.values()):
                    break
    rng = random.Random(77)
    train, test = [], []
    for label, texts in rows.items():
        rng.shuffle(texts)
        split = int(len(texts)*0.7)
        train.extend((t, label) for t in texts[:split])
        test.extend((t, label) for t in texts[split:])
    x, y = zip(*train)
    xt, yt = zip(*test)
    report = {"train": len(x), "test": len(xt), "samples": {k:len(v) for k,v in rows.items()}}
    for name, classifier in [("Bernoulli NB", BernoulliNB()), ("Multinomial NB", MultinomialNB())]:
        pipeline = make_pipeline(CountVectorizer(stop_words="english", ngram_range=(1, 3),
                                                max_features=30000, binary=name=="Bernoulli NB"),
                                 SelectKBest(chi2, k=6000), classifier)
        pipeline.fit(x, y)
        pred = pipeline.predict(xt)
        report[name] = {"accuracy": accuracy_score(yt, pred), "macro_f1": f1_score(yt, pred, average="macro")}
        joblib.dump(pipeline, ART/f"{name}.joblib")
    (ART/"bayes_scores.json").write_text(json.dumps(report, indent=2))
    print(report)


# All 16 input combinations for the 4 input logic gates
def train_gates():
    # A3/Gates.py uses exactly these truth tables and a 4-10-1 network.

    # 4 binary inputs give 2^4 possible rows
    X = np.array(list(product([0, 1], repeat=4)))
    ones = X.sum(axis=1)
    targets = {"AND": ones==4, "OR": ones>=1, "NAND": ones!=4, "NOR": ones==0,
               "XOR": ones%2==1, "XNOR": ones%2==0}
    report = {}
    for name, target in targets.items():
        model = MLPClassifier(hidden_layer_sizes=(10,), activation="relu", solver="lbfgs",
                              alpha=0.00001, max_iter=2000, random_state=77)
        model.fit(X, target.astype(int))
        predicted = model.predict(X)
        report[name] = dict(actual=target.astype(int).tolist(), predicted=predicted.tolist(),
                            accuracy=accuracy_score(target, predicted))
    (ART/"gates.json").write_text(json.dumps(report, indent=2))
    print("Gates", {k:v["accuracy"] for k,v in report.items()}, flush=True)


# Load each trained classifier with its own text preprocessing
def load_classifiers():
    models = {}
    for name, prefix, filename in [("Linear SVM", "SVM_", "SVM"), ("Decision tree", "", "id3_model")]:
        paths = [ART/f"{s}.joblib" for s in (prefix+"vectorizer", prefix+"feature_selector", filename)]
        if all(f.exists() for f in paths):
            models[name] = make_pipeline(*(joblib.load(f) for f in paths))
    for name in ("Bernoulli NB", "Multinomial NB"):
        path = ART/f"{name}.joblib"
        if path.exists():
            models[name] = joblib.load(path)
    return models


# Predict the paper domain with each of the assignment models
def classify(models, text):
    result = {}
    for name, pipeline in models.items():
        selected = pipeline[:-1].transform([text])
        result[name] = str(pipeline[-1].predict(selected)[0]) if selected.nnz else "other"
    return result


if __name__ == "__main__":
    ART.mkdir(exist_ok=True)
    train_gates()
    train_bayes()
