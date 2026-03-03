📌 Project Title

Sonar Object Classification Using Logistic Regression

1️⃣ Problem Statement

The objective of this project is to classify underwater objects as either a Rock (R) or a Mine (M) using sonar signal data.
This type of system is important in naval defense, submarine navigation, and underwater exploration, where identifying hidden mines accurately can prevent serious accidents.

2️⃣ Dataset Description (Sonar Dataset)

The dataset contains sonar signal readings bounced off underwater objects.

Total Columns: 61

60 numerical features → Energy values of sonar signals at different frequencies

1 target column (61st column) → Object type:

R → Rock

M → Mine

Each row represents one sonar scan.

Why this data matters

Different materials (rock vs metal mine) reflect sonar waves differently. These variations are captured as numerical values, which machine learning models can learn from.

3️⃣ Data Loading and Exploration
df = pd.read_csv("Copy of sonar data.csv")

Performed operations:

head() → Preview of data

describe() → Statistical summary (mean, std, min, max)

value_counts() → Distribution of Rock vs Mine samples

groupby().mean() → Average feature values for each class

👉 This step ensures:

Data is correctly loaded

No missing or abnormal values

Classes are reasonably balanced

4️⃣ Feature and Label Separation
x = df.drop(df.columns[60], axis=1)
y = df.iloc[:, [60]]

Explanation:

X (Features) → 60 sonar frequency values

Y (Label) → Object type (R or M)

This separation is mandatory for supervised learning models.

5️⃣ Train–Test Split
x_train, x_test, y_train, y_test =
train_test_split(x, y, test_size=0.1, stratify=y, random_state=1)

Why this is important:

90% Training data → Model learns patterns

10% Testing data → Model evaluation

stratify=y ensures equal proportion of Rocks and Mines in both sets

random_state=1 ensures reproducibility

6️⃣ Model Selection: Logistic Regression
model = LogisticRegression()

Why Logistic Regression?

Best suited for binary classification

Simple, fast, and interpretable

Works well when relationship between features and target is linear

Widely used as a baseline ML model

7️⃣ Model Training
model.fit(x_train, y_train)


During training:

The model learns the probability boundary between Rock and Mine

It assigns weights to each of the 60 features

Uses a sigmoid function to convert output into probability

8️⃣ Model Evaluation
Training Accuracy
accuracy_score(x_train_prediction, y_train)


Measures how well the model learned from training data

High accuracy indicates good learning

Testing Accuracy
accuracy_score(x_test_prediction, y_test)


Measures generalization ability

Similar training and testing accuracy means no overfitting

9️⃣ Real-Time Prediction (New Input)
input_data = (0.0307, 0.0523, ..., 0.0055)

Steps:

Convert input to NumPy array

Reshape into (1, 60)

Pass to trained model

Receive prediction (R or M)

prediction = model.predict(input_data_reshaped)

Output Interpretation:

R → Rock

M → Mine

🔍 Final Output Logic
if prediction[0] == 'R':
    print("The object is a Rock")
else:
    print("The object is a Mine")


This makes the output human-readable and understandable.

🔐 Applications of This Project

Naval mine detection systems

Underwater robotics

Submarine navigation safety

Defense and maritime surveillance

⚠️ Limitations

Logistic Regression assumes linear separability

Performance may drop with noisy sonar data

Cannot capture complex non-linear patterns

🚀 Future Improvements

Use SVM, Random Forest, or Neural Networks

Apply feature scaling (StandardScaler)

Perform cross-validation

Deploy as a web app or API

🎯 Conclusion

This project successfully demonstrates how machine learning can be used to classify sonar signals and identify underwater objects. By using Logistic Regression, the system achieves reliable accuracy while maintaining simplicity and interpretability, making it suitable for real-world deployment with further enhancements.

