import json
import os
import joblib
import sklearn # pip install scikit-learn
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.tree import DecisionTreeClassifier # for id3
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from datasets import load_dataset # pip install datasets
import kagglehub # pip install kagglehub
from sklearn.feature_selection import SelectKBest, chi2


# downloading the dataset 
path = kagglehub.dataset_download("Cornell-University/arxiv")
dataset_files=[f for f in os.listdir(path) if f.endswith('.json')]
full_file_path=os.path.join(path,dataset_files[0])
print("Path to dataset files:", path)
print("Full path to dataset file:", full_file_path)

# Data has some legacy formatting issues
# making physics,Bio,ComScienc,Math prefixes 

CS_PREFIXES = ("cs.", "cs", "cmp-lg")
MATH_PREFIXES = ("math.", "math", "alg-geom", "dg-ga", "funct-an", "q-alg")
BIO_PREFIXES = ("q-bio.", "q-bio")
PHYSICS_PREFIXES = (
    "astro-ph", "cond-mat", "gr-qc", "hep-ex", "hep-lat", 
    "hep-ph", "hep-th", "math-ph", "nlin", "nucl-ex", 
    "nucl-th", "physics", "quant-ph"
)

def map_domain(category):
    if not category:
        return None
    primary_domain = category.split()[0].lower()
    if any(primary_domain.startswith(prefix) for prefix in CS_PREFIXES):
        return "computer_science"
    if any(primary_domain.startswith(p) for p in PHYSICS_PREFIXES):
        return "physics"
    if any(primary_domain.startswith(prefix) for prefix in MATH_PREFIXES):
        return "mathematics"
    if any(primary_domain.startswith(p) for p in BIO_PREFIXES):
        return "biology"




# samples per class
samples_per_class = 40000
collected={
    "computer_science":[],
    "physics":[],
    "mathematics":[],
    "biology":[]
}

with open(full_file_path,"r",encoding="utf-8") as file:
    for i, line in enumerate(file):
        
        data=json.loads(line)
        category=map_domain(data.get("categories",""))
        abstract=data.get("abstract","")

        if category and abstract:
            if len(collected[category]) <samples_per_class:
                collected[category].append(abstract)

            # if all 4 categories have enough samples, we stop
            if all(len(items)>=samples_per_class for items in collected.values()):
                break


        #getting the first category/domain
        #primary_domain=category.split()[0].split(".")[0]

    #Spliting to train and test
    train_text,train_label=[],[]
    test_text,test_label=[],[]

    for domain,abstracts in collected.items():
        split_index=int(len(abstracts)*0.7) # 70% for training, 30% for testing

        train_text.extend(abstracts[:split_index]) # we are training it on abstracts of the papers
        train_label.extend([domain]*split_index) # the category to predict

        test_text.extend(abstracts[split_index:]) # we are testing it on abstracts of the papers
        test_label.extend([domain]*(len(abstracts)-split_index)) # the category to predict

print(f"\nFinal Split: {len(train_text)} training samples, {len(test_text)} test samples.")

# Now the vectorizer will convert the text data into numerical features
vectorizer=CountVectorizer(stop_words="english",
                           ngram_range=(1, 2),     # Capture single words AND two word phrases
                        max_features=15000,      # Expanding vocabulary capacity
                         binary=True)   

X_train_b=vectorizer.fit_transform(train_text)
X_test_b=vectorizer.transform(test_text)
y_train=train_label
y_test=test_label

Selector=SelectKBest(chi2, k=4000)
X_train=Selector.fit_transform(X_train_b, y_train)
X_test=Selector.transform(X_test_b)

y_train=train_label
y_test=test_label

#Training the ID3 classifier
print("Training the ID3 classifier...")
id3_tree=DecisionTreeClassifier(criterion="entropy",max_depth=50,random_state=42,
                                min_samples_split=30,min_samples_leaf=15)
id3_tree.fit(X_train,y_train)

# evaluating the model
y_pred=id3_tree.predict(X_test)
accuracy=accuracy_score(y_test,y_pred)
print(f"Accuracy of the ID3 classifier: {accuracy*100:.2f}%")
print("Classification Report:") 
print(classification_report(y_test,y_pred))

# overfitting check
train_pred = id3_tree.predict(X_train)
print(f"Train accuracy: {accuracy_score(y_train, train_pred)*100:.2f}%")


# saving the model and vectorizer for future use
# Save artifacts
joblib.dump(id3_tree, "id3_model.joblib")
joblib.dump(vectorizer, "vectorizer.joblib")
