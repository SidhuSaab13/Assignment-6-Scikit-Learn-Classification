# INFO-B 211 — Assignment 6 (Scikit-Learn): Breast Cancer Classification

**Goal:** Use **Scikit-Learn** to train and compare three machine-learning classifiers on the **built-in breast cancer dataset**.  

## Dataset
- Dataset: `load_breast_cancer()` from `sklearn.datasets`  
- It’s already included in Scikit-Learn — no download needed.  

## What I did
1) Loaded the dataset and split it with `train_test_split(test_size=0.2, random_state=42)`.  
2) Built three models:  
   - **Logistic Regression** (linear)  
   - **SVC (RBF kernel)** (non-linear)  
   - **Random Forest** (ensemble of trees)  
3) Used a pipeline with `StandardScaler()` where needed.  
4) Trained each model and evaluated using:  
   - Accuracy  
   - Precision  
   - Recall  
   - F1 Score  
   - ROC-AUC  
5) Saved results automatically:  
   - `results/` → metrics CSV, summary JSON, confusion matrices  
   - `plots/` → ROC curve images for each model  
6) Picked the best model by highest **F1**, tie-break with **ROC-AUC**.  
   - My top model = **Logistic Regression** (F1 ≈ 0.986, ROC-AUC ≈ 0.996).  

## How to run
```bash
python3 main.py
```
The script will:
- Create `results/` and `plots/` next to the file  
- Train all three models  
- Print the metrics table and save all outputs  

## Example Output
```
== Metrics ==
             model  accuracy  precision  recall    f1    roc_auc
LogisticRegression   0.982      0.986     0.986    0.986    0.9957
SVC_RBF             0.982      0.986     0.986    0.986    0.9950
RandomForest        0.947      0.958     0.958    0.958    0.9937
```

**Best Model:** Logistic Regression — balances precision and recall with very high AUC.  

## Files in my repo
```
main.py
README.md
requirements.txt
chatlog/ChatGPT_Log.txt
.gitignore
```
