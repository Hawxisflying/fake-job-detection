import pandas as pd
import re
import matplotlib.pyplot as plt
import seaborn as sns
#from wordcloud import WordCloud
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, roc_curve, auc
)
import joblib

# ==============================================================
# Load dataset
# ==============================================================
df = pd.read_csv('fake_job_postings.csv')

df = df.sample(frac=1.0, random_state=42)

print("Dataset size used:", len(df))


# Balance dataset (reduce real jobs)
# real = df[df['fraudulent'] == 0]
# fake = df[df['fraudulent'] == 1]

# real_sample = real.sample(n=len(fake)*5, random_state=42)

# df = pd.concat([real_sample, fake])

# Fill missing text columns
text_cols = ['title', 'company_profile', 'description', 'requirements', 'benefits']
for c in text_cols:
    if c not in df.columns:
        df[c] = ''
df[text_cols] = df[text_cols].fillna('').astype(str)

# ==============================================================
# Text Cleaning Function
# ==============================================================
def clean_text(s):
    s = s.lower()
    s = re.sub(r'https?://\S+|www\.\S+', ' ', s)
    s = re.sub(r'[^a-z0-9\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

# Combine text columns into one
df['text'] = (df['title'] + ' ' + df['company_profile'] + ' ' +
              df['description'] + ' ' + df['requirements'] + ' ' +
              df['benefits']).apply(clean_text)

# ==============================================================
# ==== Visualization Step (Preprocessing Visualizations) ====
# ==============================================================

# 1️⃣ Class distribution (Real vs Fake)
sns.countplot(x='fraudulent', data=df, hue='fraudulent', palette='crest', legend=False)
plt.title('Distribution of Real vs Fake Job Postings')
plt.xlabel('Fraudulent (0 = Real, 1 = Fake)')
plt.ylabel('Count')
plt.show()

# 2️⃣ Missing value heatmap
plt.figure(figsize=(10, 5))
sns.heatmap(df.isnull(), cbar=False, cmap='coolwarm')
plt.title('Missing Value Heatmap Before Cleaning')
plt.show()

# # 3️⃣ WordCloud for fake job postings
# fake_jobs = df[df['fraudulent'] == 1]['text'].str.cat(sep=' ')
# wordcloud = WordCloud(width=800, height=400, background_color='white').generate(fake_jobs)
# plt.figure(figsize=(10, 5))
# plt.imshow(wordcloud, interpolation='bilinear')
# plt.axis('off')
# plt.title('Common Words in Fake Job Postings')
# plt.show()

# ==============================================================
# Feature extraction
# ==============================================================
X = df['text']
y = df['fraudulent'].astype(int)

vectorizer = TfidfVectorizer(max_features=1200, stop_words='english')
X_vec = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.45, random_state=42, stratify=y
)

# ==============================================================
# Model Training
# ==============================================================
model = LogisticRegression(max_iter=300, class_weight='balanced')
model.fit(X_train, y_train)

# ==============================================================
# Evaluation
# ==============================================================
preds = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]

# Extract metrics from classification report
report = classification_report(y_test, preds, output_dict=True)

metrics = {
    "accuracy": accuracy_score(y_test, preds),
    "precision": report["weighted avg"]["precision"],
    "recall": report["weighted avg"]["recall"],
    "f1": report["weighted avg"]["f1-score"]
}

joblib.dump(metrics, "model_metrics.joblib")
print("✅ Metrics saved successfully!")

print("Accuracy:", accuracy_score(y_test, preds))
print("\nClassification Report:\n", classification_report(y_test, preds))

# Confusion Matrix Visualization
cm = confusion_matrix(y_test, preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Real', 'Fake'])
disp.plot(cmap='Purples')
plt.title('Confusion Matrix for Fake Job Detection')
plt.show()

# ==============================================================
# ROC Curve Visualization
# ==============================================================
fpr, tpr, _ = roc_curve(y_test, probs)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve for Fake Job Detection Model')
plt.legend(loc='lower right')
plt.show()

# ==============================================================
# Save Model and Vectorizer
# ==============================================================
joblib.dump(model, 'fakejob_logreg_model.joblib')
joblib.dump(vectorizer, 'tfidf_vectorizer.joblib')
print("✅ Model and vectorizer saved successfully!")
    
# print(df.head())