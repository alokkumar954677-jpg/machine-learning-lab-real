import { Lesson } from '../types';

export const PYTHON_LESSONS: Lesson[] = [
  {
    id: 'py-variables-operators',
    moduleId: 'python',
    moduleTitle: 'Python for ML',
    chapter: '1. Python Fundamentals',
    title: 'Python Basics, Variables, Data Types & Operators',
    shortDef: 'Variables store values in memory using core Python types (int, float, str, bool) manipulated with arithmetic, comparison, and logical operators.',
    plainEnglish: 'Variables act like labeled storage boxes holding numbers (int/float), text (str), or True/False flags (bool) — every ML feature and model parameter lives in variables like these.',
    everydayExample: 'Storing learning_rate = 0.01 (float), epochs = 100 (int), model_name = "Ridge" (str), is_fitted = True (bool).',
    workingSteps: [
      'Assign dynamically without declaring type keyword: x = 5.',
      'Check exact type with type(x).',
      'Use arithmetic (+, -, *, /, //, **, %), comparison (==, !=, <, >), and logical (and, or, not) operators.',
    ],
    pythonCode: `learning_rate = 0.01       # float
n_neighbors = 5            # int
algo = "KNN"               # str
scaled = True              # bool

squared_error = (10 - 7) ** 2
print(type(learning_rate).__name__, "| Error:", squared_error, "| Ready:", scaled and n_neighbors > 1)`,
    pythonOutput: `float | Error: 9 | Ready: True`,
    levels: {
      beginner: 'Python automatically detects whether a value is an integer (5), decimal float (0.01), text string ("KNN"), or boolean (True/False).',
      intermediate: 'Note that ** is exponentiation (3**2 = 9) and // is floor division (7//2 = 3).',
      advanced: 'Python floats are IEEE 754 64-bit doubles; NumPy later optimizes contiguous typed memory arrays for speed.',
    },
    quiz: {
      id: 'q-py-1',
      question: 'What is the output of 2 ** 3 + 7 // 2 in Python?',
      options: ['9.5', '11', '12', '8'],
      correctIndex: 1,
      explanation: '2 ** 3 is 8, and floor division 7 // 2 is 3; 8 + 3 = 11.',
    },
  },
  {
    id: 'py-conditions-loops',
    moduleId: 'python',
    moduleTitle: 'Python for ML',
    chapter: '1. Python Fundamentals',
    title: 'Conditions (if/elif/else) & Loops (for/while)',
    shortDef: 'Conditional branches route logic based on true/false checks, while for/while loops iterate over datasets and optimization epochs.',
    plainEnglish: 'if-elif-else statements let your code choose paths (just like a Decision Tree split), while for/while loops repeat calculations across dataset rows or training epochs.',
    everydayExample: 'Stopping Gradient Descent early in a while loop as soon as loss drops below 0.001.',
    workingSteps: [
      'Use indentation (4 spaces) to define blocks inside if, elif, else.',
      'Use for x in items: to iterate over rows or epochs.',
      'Use while condition: when stopping depends on convergence.',
    ],
    pythonCode: `losses = [12.4, 5.1, 1.8, 0.3]
for epoch, loss in enumerate(losses, start=1):
    status = "Converged" if loss < 1.0 else "Training"
    print(f"Epoch {epoch}: loss={loss} -> {status}")`,
    pythonOutput: `Epoch 1: loss=12.4 -> Training
Epoch 2: loss=5.1 -> Training
Epoch 3: loss=1.8 -> Training
Epoch 4: loss=0.3 -> Converged`,
    levels: {
      beginner: 'enumerate() gives both index and item cleanly in one loop.',
      intermediate: 'Prefer vectorized NumPy operations over Python for-loops when computing over thousands of rows.',
      advanced: 'Generator expressions inside sum(...) compute streaming aggregates in O(1) extra memory.',
    },
    quiz: {
      id: 'q-py-2',
      question: 'Which keyword stops a Python loop immediately?',
      options: ['skip', 'stop', 'break', 'pass'],
      correctIndex: 2,
      explanation: 'break exits the innermost loop immediately, whereas continue jumps to the next iteration.',
    },
  },
  {
    id: 'py-functions-comprehensions',
    moduleId: 'python',
    moduleTitle: 'Python for ML',
    chapter: '1. Python Fundamentals',
    title: 'Functions, Strings & List Comprehensions',
    shortDef: 'Functions package reusable ML calculations (def), Strings process text data, and List Comprehensions transform lists concisely in one line.',
    plainEnglish: 'Functions wrap reusable formulas (like MSE) under one clean name so you never repeat code, while list comprehensions transform an entire list in a single readable line.',
    everydayExample: 'Computing squared residuals [ (y - p)**2 for y, p in zip(actual, pred) ].',
    workingSteps: [
      'Define reusable logic with def fn(arg1, arg2=default): return value.',
      'Use string methods .strip(), .lower(), .split(",") to clean raw text columns.',
      'Use [expr for x in iterable if cond] for readable transformations.',
    ],
    pythonCode: `def mse(y_true, y_pred):
    errors = [(a - p) ** 2 for a, p in zip(y_true, y_pred)]
    return sum(errors) / len(errors)

raw_label = "  Yes  "
print("Cleaned:", raw_label.strip().lower())
print("MSE:", mse([10, 20, 30], [11, 18, 31]))`,
    pythonOutput: `Cleaned: yes
MSE: 2.0`,
    levels: {
      beginner: 'Always return a computed value from functions instead of only printing inside them.',
      intermediate: 'zip(list1, list2) pairs corresponding elements cleanly for residual calculations.',
      advanced: 'Default mutable arguments (like def f(x=[])) are a classic Python trap — always use None instead.',
    },
    quiz: {
      id: 'q-py-3',
      question: 'What does [x * 2 for x in [1, 2, 3] if x > 1] produce?',
      options: ['[2, 4, 6]', '[4, 6]', '[2, 4]', '[1, 2, 3]'],
      correctIndex: 1,
      explanation: 'Only 2 and 3 satisfy x > 1, so doubling them yields [4, 6].',
    },
  },
  {
    id: 'py-collections',
    moduleId: 'python',
    moduleTitle: 'Python for ML',
    chapter: '2. Data Structures',
    title: 'Lists, Tuples, Sets & Dictionaries',
    shortDef: 'Python’s four core collections: mutable ordered Lists, immutable Tuples, unique-element Sets, and key-value Dictionaries.',
    plainEnglish: 'Lists [] can be edited freely, Tuples () stay locked once created, Sets {} remove duplicates automatically, and Dictionaries {} store Key:Value pairs like {"accuracy": 0.92}.',
    everydayExample: 'A Dictionary storing evaluation metrics {"MAE": 2.4, "RMSE": 3.1, "R2": 0.89}.',
    workingSteps: [
      'List [1, 2, 3]: ordered, editable, allows duplicates.',
      'Tuple (36, 6): ordered, immutable — used by df.shape and coordinates.',
      'Set {"CS", "IT"}: unordered, unique items — fast membership checks.',
      'Dict {"k": 5}: maps feature/metric names to values.',
    ],
    pythonCode: `features = ["Area", "Rooms", "Area"]
unique_features = set(features)
shape = (100, len(unique_features))
metrics = {"R2": 0.91, "RMSE": 4.2}

print("Unique:", sorted(unique_features), "| Shape:", shape, "| R2:", metrics["R2"])`,
    pythonOutput: `Unique: ['Area', 'Rooms'] | Shape: (100, 2) | R2: 0.91`,
    levels: {
      beginner: 'Use Lists for sequences you modify, Tuples for fixed dimensions, Sets for unique categories, and Dicts for labeled lookups.',
      intermediate: 'Dictionary & Set lookups run in O(1) average time via hash tables.',
      advanced: 'Python 3.7+ preserves insertion order in Dictionaries.',
    },
    quiz: {
      id: 'q-py-4',
      question: 'Which Python collection guarantees no duplicate values?',
      options: ['List', 'Tuple', 'Set', 'String'],
      correctIndex: 2,
      explanation: 'A Set automatically deduplicates elements.',
    },
  },
  {
    id: 'py-files-exceptions-modules',
    moduleId: 'python',
    moduleTitle: 'Python for ML',
    chapter: '2. Data Structures',
    title: 'File Handling, Exception Handling & Modules',
    shortDef: 'Safely read/write files using context managers (with open), catch runtime failures via try/except, and organize reusable code into modules.',
    plainEnglish: 'Use "with open" so files close safely when done, try/except blocks so unexpected bad inputs do not crash your script, and import statements to reuse trusted ML libraries.',
    everydayExample: 'Handling missing CSV files gracefully with try/except FileNotFoundError.',
    workingSteps: [
      'Use with open("data.csv", "r") as f: so files auto-close.',
      'Wrap risky parsing/division inside try: ... except ValueError as e:.',
      'Import standard or ML packages using import numpy as np.',
    ],
    pythonCode: `import math

def safe_divide(a, b):
    try:
        return round(a / b, 4)
    except ZeroDivisionError:
        return "Cannot divide by zero!"

print("10 / 4 =", safe_divide(10, 4))
print("10 / 0 =", safe_divide(10, 0), "| sqrt(16) =", math.sqrt(16))`,
    pythonOutput: `10 / 4 = 2.5
10 / 0 = Cannot divide by zero! | sqrt(16) = 4.0`,
    levels: {
      beginner: 'try/except prevents unexpected input errors from crashing your script.',
      intermediate: 'Always catch specific exceptions (ZeroDivisionError, ValueError) rather than bare except:.',
      advanced: 'Modules and packages allow clean separation between data ingestion, preprocessing, and evaluation.',
    },
    quiz: {
      id: 'q-py-5',
      question: 'Why is `with open(...) as f:` preferred over `f = open(...)`?',
      options: ['It automatically closes the file even if an error occurs', 'It makes files smaller', 'It trains ML models faster', 'It converts XLSX to CSV'],
      correctIndex: 0,
      explanation: 'The context manager ensures the file handle is reliably closed when exiting the block.',
    },
  },
  {
    id: 'py-oop',
    moduleId: 'python',
    moduleTitle: 'Python for ML',
    chapter: '3. Object-Oriented Programming',
    title: 'OOP: Classes, Objects, Constructors, Inheritance, Encapsulation & Polymorphism',
    shortDef: 'OOP bundles data (attributes) and behavior (methods) into Classes. Scikit-learn itself is built on OOP (.fit, .predict, BaseEstimator inheritance).',
    plainEnglish: 'Every Scikit-learn model is built with OOP! A Class is the blueprint, an Object is the live model instance, __init__ sets hyperparameters, and shared .fit()/.predict() methods demonstrate Polymorphism.',
    everydayExample: 'LinearRegression() and DecisionTreeClassifier() are both Classes sharing the same .fit(X, y) and .predict(X) interface!',
    workingSteps: [
      'Class & Object: class SimpleMeanModel defines blueprint; m = SimpleMeanModel() creates instance.',
      'Constructor (__init__): initializes hyperparameters and internal state.',
      'Encapsulation: keeps learned _mean private/internal while exposing clean fit/predict methods.',
      'Inheritance: child estimator inherits common score() methods from BaseModel.',
      'Polymorphism: different models respond to the same .predict(X) call differently.',
    ],
    pythonCode: `class BaseRegressor:
    def score_mae(self, y_true, y_pred):
        return sum(abs(a - p) for a, p in zip(y_true, y_pred)) / len(y_true)

class MeanRegressor(BaseRegressor):  # Inheritance
    def __init__(self):              # Constructor
        self._mean = 0.0             # Encapsulated attribute

    def fit(self, y):
        self._mean = sum(y) / len(y)
        return self

    def predict(self, n):            # Polymorphic predict
        return [self._mean] * n

model = MeanRegressor().fit([10, 20, 30])
preds = model.predict(3)
print("Predictions:", preds, "| MAE:", model.score_mae([10, 20, 30], preds))`,
    pythonOutput: `Predictions: [20.0, 20.0, 20.0] | MAE: 6.666666666666667`,
    levels: {
      beginner: 'Every time you write model = LinearRegression(), you are creating an Object from a Class!',
      intermediate: 'Scikit-learn’s TransformerMixin and BaseEstimator use Inheritance so custom transformers plug straight into Pipeline.',
      advanced: 'Polymorphism lets GridSearchCV evaluate Ridge, SVR, and RandomForest identically via .fit(), .predict(), and .score().',
    },
    quiz: {
      id: 'q-py-oop',
      question: 'Which method acts as the constructor when instantiating a Python class?',
      options: ['__fit__', '__init__', '__predict__', '__start__'],
      correctIndex: 1,
      explanation: '__init__(self, ...) runs automatically when a new object is created.',
    },
  },
  // Libraries
  {
    id: 'lib-numpy',
    moduleId: 'python',
    moduleTitle: 'Python for ML',
    chapter: '4. Core ML Libraries',
    title: 'NumPy (Vectors, Matrices & Vectorization)',
    shortDef: 'NumPy provides fast multidimensional ndarray objects, linear algebra operations (dot product, transpose, inverse), and vectorized broadcasting.',
    plainEnglish: 'NumPy is the numerical math engine of ML! Regular Python lists loop slowly, whereas NumPy arrays compute dot products, matrix multiplications, means, and standard deviations across thousands of rows in milliseconds.',
    everydayExample: 'Computing dot product X @ w + b for 10,000 houses in milliseconds without writing any Python loop.',
    workingSteps: [
      'Create multi-dimensional ndarrays via np.array() with consistent numeric dtypes.',
      'Check shapes and dimensions (.shape, .ndim) before matrix operations.',
      'Use vectorized arithmetic (+, *, @) and axis aggregations (axis=0 columns, axis=1 rows).',
    ],
    formulaLatex: '\\hat{y} = X \\cdot w + b',
    pythonCode: `import numpy as np

X = np.array([[1, 2], [3, 4], [5, 6]])
w = np.array([2.0, 0.5])
b = 1.0

y_hat = X @ w + b   # Vectorized dot product + broadcast bias
print("Shape:", X.shape, "| Mean:", X.mean(axis=0).tolist())
print("Predictions:", y_hat.tolist())`,
    pythonOutput: `Shape: (3, 2) | Mean: [3.0, 4.0]
Predictions: [4.0, 9.0, 14.0]`,
    levels: {
      beginner: 'axis=0 computes down columns (one stat per feature); axis=1 computes across each row.',
      intermediate: 'Vectorization (@, +, *) runs compiled C loops under the hood, 50×–100× faster than Python loops.',
      advanced: 'np.linalg.svd, np.linalg.eig, and np.linalg.inv power PCA and Normal Equation solvers.',
    },
    quiz: {
      id: 'q-lib-numpy',
      question: 'In NumPy, what does X.mean(axis=0) compute for a 2D dataset (rows × features)?',
      options: ['Mean of each row', 'Mean of each column/feature', 'Sum of the matrix', 'Inverse matrix'],
      correctIndex: 1,
      explanation: 'axis=0 collapses rows, returning one mean per column.',
    },
  },
  {
    id: 'lib-pandas',
    moduleId: 'python',
    moduleTitle: 'Python for ML',
    chapter: '4. Core ML Libraries',
    title: 'Pandas (DataFrames, EDA & Cleaning)',
    shortDef: 'Pandas loads CSV/Excel files into labeled DataFrames for inspecting, filtering, grouping, handling missing values, and preparing features.',
    plainEnglish: 'Think of Pandas as programmable Excel for Python! Loading CSVs (read_csv), filling missing cells (fillna), selecting columns, and computing groupby summaries all happen cleanly in Pandas.',
    everydayExample: 'df.groupby("City")["Price"].mean() to compare average house price by city.',
    workingSteps: [
      'Load tabular data with pd.read_csv() or pd.read_excel() into a DataFrame.',
      'Inspect schema, summary stats, and missing values via .info(), .describe(), and .isna().sum().',
      'Clean duplicates, impute nulls, and aggregate groups before passing values to Scikit-learn.',
    ],
    pythonCode: `import pandas as pd

df = pd.DataFrame({
    "City": ["Delhi", "Pune", "Delhi"],
    "Price": [80, 55, None]
})
df["Price"] = df["Price"].fillna(df["Price"].median())
print(df.groupby("City")["Price"].mean())`,
    pythonOutput: `City
Delhi    73.75
Pune     55.00
Name: Price, dtype: float64`,
    levels: {
      beginner: 'Key commands: df.head(), df.info(), df.describe(), df.isna().sum(), df.drop_duplicates().',
      intermediate: 'Use .loc[] for label-based indexing and .iloc[] for integer-position indexing.',
      advanced: 'Avoid chained assignment warnings; always create clean copies before mutating split subsets.',
    },
    quiz: {
      id: 'q-lib-pandas',
      question: 'Which Pandas call counts missing values per column?',
      options: ['df.shape()', 'df.isna().sum()', 'df.head()', 'df.corr()'],
      correctIndex: 1,
      explanation: 'df.isna() flags nulls as True (1), and .sum() totals them column-wise.',
    },
  },
  {
    id: 'lib-matplotlib',
    moduleId: 'python',
    moduleTitle: 'Python for ML',
    chapter: '4. Core ML Libraries',
    title: 'Matplotlib (Histograms, Scatter & Loss Curves)',
    shortDef: 'Matplotlib is Python’s foundational plotting library for line plots, scatterplots, histograms, bar charts, and training convergence curves.',
    plainEnglish: 'Matplotlib lets you see your data visually — scatterplots, histograms, and gradient descent loss curves are all built with simple plotting commands.',
    everydayExample: 'Plotting Training Error vs Epochs to visually spot Overfitting.',
    workingSteps: [
      'Prepare x and y sequences from NumPy arrays or Pandas columns.',
      'Call plt.plot(), plt.scatter(), or plt.hist() depending on relationship vs distribution.',
      'Label title, axes, and legends clearly to diagnose trends and outliers.',
    ],
    pythonCode: `import matplotlib.pyplot as plt

epochs = [1, 2, 3, 4]
loss = [10.2, 4.5, 1.9, 0.7]
plt.plot(epochs, loss, marker="o")
plt.title("Gradient Descent Convergence")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
# plt.show() renders the figure`,
    pythonOutput: `Line chart created: 4 epochs vs decreasing MSE loss [10.2 -> 0.7]`,
    levels: {
      beginner: 'Always add plt.title(), plt.xlabel(), and plt.ylabel() so graphs are readable.',
      intermediate: 'Use plt.subplots(1, 2) to compare before/after cleaning charts side-by-side.',
      advanced: 'Matplotlib figure objects integrate with confusion matrices and ROC curve displays.',
    },
    quiz: {
      id: 'q-lib-mpl',
      question: 'Which Matplotlib function creates a 2D scatter plot of X vs Y?',
      options: ['plt.hist()', 'plt.scatter(x, y)', 'plt.bar()', 'plt.boxplot()'],
      correctIndex: 1,
      explanation: 'plt.scatter(x, y) plots individual (x, y) coordinate points.',
    },
  },
  {
    id: 'lib-seaborn',
    moduleId: 'python',
    moduleTitle: 'Python for ML',
    chapter: '4. Core ML Libraries',
    title: 'Seaborn (Heatmaps, Boxplots & Pairplots)',
    shortDef: 'Seaborn builds on Matplotlib to render statistical visualizations effortlessly — correlation heatmaps, boxplots, violin plots, and pairplots.',
    plainEnglish: 'Seaborn creates clean statistical charts in a single line — such as a color-coded correlation heatmap or multi-feature pairplot.',
    everydayExample: 'sns.heatmap(df.corr(), annot=True) to instantly highlight correlated features.',
    workingSteps: [
      'Pass a clean Pandas DataFrame directly to Seaborn functions.',
      'Use sns.heatmap(df.corr()) for correlations, sns.boxplot() for outliers, and sns.pairplot() for feature relationships.',
      'Color points by target label using the hue parameter to inspect class separation.',
    ],
    pythonCode: `import seaborn as sns
import pandas as pd

df = pd.DataFrame({"X1": [1,2,3], "X2": [2,4,6], "Y": [10,20,30]})
corr = df.corr()
print("Heatmap matrix ready:\n", corr.round(2))`,
    pythonOutput: `Heatmap matrix ready:
      X1   X2    Y
X1  1.0  1.0  1.0
X2  1.0  1.0  1.0
Y   1.0  1.0  1.0`,
    levels: {
      beginner: 'Use hue="Target" in sns.scatterplot or sns.pairplot to color points by class.',
      intermediate: 'sns.boxplot(x="Category", y="Numeric", data=df) compares distributions across groups cleanly.',
      advanced: 'Pairplots + correlation heatmaps quickly expose multicollinearity before fitting linear models.',
    },
    quiz: {
      id: 'q-lib-sns',
      question: 'Which Seaborn function renders a color-coded correlation matrix?',
      options: ['sns.heatmap()', 'sns.lineplot()', 'sns.countplot()', 'sns.rugplot()'],
      correctIndex: 0,
      explanation: 'sns.heatmap(df.corr(), annot=True) visualizes pairwise correlations.',
    },
  },
  {
    id: 'lib-scipy',
    moduleId: 'python',
    moduleTitle: 'Python for ML',
    chapter: '4. Core ML Libraries',
    title: 'SciPy (Statistics, Distributions & Hypothesis Tests)',
    shortDef: 'SciPy provides scientific math modules including probability distributions (normal, binomial), t-tests, p-values, chi-square tests, and optimization.',
    plainEnglish: 'SciPy handles statistical tests and probability distributions — computing p-values, t-tests, normal bell curves, and chi-square independence checks.',
    everydayExample: 'Running an independent t-test to check whether Group A’s average score is statistically different from Group B’s.',
    workingSteps: [
      'Formulate null hypothesis H₀ (no real difference) and choose significance level α = 0.05.',
      'Run statistical test (ttest_ind, chi2_contingency, or pearsonr) from scipy.stats.',
      'Compare p-value against α to decide if observed differences are statistically meaningful.',
    ],
    pythonCode: `from scipy import stats

group_a = [78, 82, 85, 80, 84]
group_b = [68, 70, 72, 69, 71]
t_stat, p_val = stats.ttest_ind(group_a, group_b)
print(f"t-statistic: {t_stat:.3f}, p-value: {p_val:.6f}")`,
    pythonOutput: `t-statistic: 8.133, p-value: 0.000039`,
    levels: {
      beginner: 'p-value < 0.05 typically indicates the observed difference is unlikely due to random chance alone.',
      intermediate: 'scipy.stats.chi2_contingency tests independence between categorical features and target.',
      advanced: 'scipy.sparse matrices efficiently store high-dimensional One-Hot encoded features.',
    },
    quiz: {
      id: 'q-lib-scipy',
      question: 'If a t-test yields p-value = 0.0002 (threshold α = 0.05), what is concluded?',
      options: ['Groups are identical', 'Statistically significant difference (reject H₀)', 'Data is corrupted', 'R² = 1'],
      correctIndex: 1,
      explanation: 'Since p < 0.05, we reject the null hypothesis of equal means.',
    },
  },
  {
    id: 'lib-sklearn',
    moduleId: 'python',
    moduleTitle: 'Python for ML',
    chapter: '4. Core ML Libraries',
    title: 'Scikit-learn (Unified Classical ML Toolkit)',
    shortDef: 'Scikit-learn provides consistent Estimator, Transformer, Pipeline, and Metrics APIs for almost every classical ML algorithm.',
    plainEnglish: 'Scikit-learn is the complete classical ML toolkit! Whether running Regression, Classification, Clustering, PCA, or Train-Test Split, almost every tool follows the same clean .fit() / .predict() workflow.',
    everydayExample: 'Building a leakage-free Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression())]).',
    workingSteps: [
      'Split X and y first using train_test_split() to isolate unseen test data.',
      'Chain preprocessing transformers and an estimator inside Pipeline().',
      'Call .fit(X_train, y_train) once, then evaluate on X_test with .predict() and .score().',
    ],
    pythonCode: `from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier

X = [[1, 2], [2, 3], [8, 8], [9, 9], [1.5, 2.5], [8.5, 9.2]]
y = [0, 0, 1, 1, 0, 1]

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.33, random_state=42)
pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=3))])
pipe.fit(X_tr, y_tr)
print("Test Accuracy:", pipe.score(X_te, y_te))`,
    pythonOutput: `Test Accuracy: 1.0`,
    levels: {
      beginner: 'Remember the 3-verb pattern: .fit() learns, .transform() modifies features, .predict() outputs answers.',
      intermediate: 'Use Pipeline + ColumnTransformer to prevent preprocessing leakage across train/test and cross-validation.',
      advanced: 'GridSearchCV and RandomizedSearchCV automate hyperparameter search safely over Pipelines.',
    },
    quiz: {
      id: 'q-lib-sk',
      question: 'Which Scikit-learn class chains preprocessing steps and an estimator safely without test leakage?',
      options: ['DataFrame', 'Pipeline', 'ndarray', 'Heatmap'],
      correctIndex: 1,
      explanation: 'Pipeline fits transformers strictly on training data during fit/CV and applies them consistently during predict.',
    },
  },
];
