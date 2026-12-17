import { Lesson } from '../types';

export const FOUNDATIONS_LESSONS: Lesson[] = [
  {
    id: 'ai-basics',
    moduleId: 'foundations',
    moduleTitle: 'ML Foundations',
    chapter: '1. Core Concepts',
    title: 'Artificial Intelligence',
    shortDef: 'Artificial Intelligence (AI) is the broad science of building computer systems capable of performing tasks that normally require human reasoning, perception, or decision-making.',
    plainEnglish: 'AI is the big umbrella for building smart software that can reason, recognize patterns, and make decisions like a human — whether using hand-written rules or learning from data.',
    everydayExample: 'A chess-playing program, a smart thermostat adjusting room temperature, or a spam filter protecting your inbox.',
    diagramType: 'types-of-ml',
    workingSteps: [
      'Receive an input or observation from the world (text, sensor reading, table row).',
      'Apply either pre-written logic rules OR learned mathematical patterns.',
      'Produce an intelligent decision, prediction, or recommended action.',
    ],
    pythonCode: `# Rule-based AI example (no learning from data yet)
def smart_ac_rule(temp_c):
    if temp_c > 26:
        return "Turn Cooling ON"
    elif temp_c < 18:
        return "Turn Heating ON"
    return "Maintain Idle"

print(smart_ac_rule(31))`,
    pythonOutput: `Turn Cooling ON`,
    levels: {
      beginner: 'AI simply means making machines behave smartly. Early AI used fixed if-else rules written by programmers.',
      intermediate: 'AI encompasses symbolic logic, search algorithms, expert systems, and Machine Learning. Classical ML is the data-driven subset of AI.',
      advanced: 'Modern AI balances search/optimization (A*, minimax), probabilistic reasoning (Bayesian networks), and statistical learning theory (VC dimension, generalization bounds).',
    },
    quiz: {
      id: 'q-ai-basics',
      question: 'Which statement best describes Artificial Intelligence?',
      options: [
        'AI only means training models on spreadsheets.',
        'AI is the broad field of creating systems that perform tasks requiring human-like intelligence.',
        'AI and Linear Regression are identical terms.',
        'AI cannot use rule-based logic.',
      ],
      correctIndex: 1,
      explanation: 'AI is the broad umbrella covering both rule-based systems and data-driven Machine Learning.',
    },
    relatedIds: ['ml-basics', 'ai-vs-ml'],
  },
  {
    id: 'ml-basics',
    moduleId: 'foundations',
    moduleTitle: 'ML Foundations',
    chapter: '1. Core Concepts',
    title: 'Machine Learning',
    shortDef: 'Machine Learning (ML) is a subset of AI where computers learn patterns directly from historical data instead of following explicitly programmed rules.',
    plainEnglish: 'In Machine Learning, we do not hand-code every rule. Instead, we show the computer past examples and answers so it discovers the pattern itself and predicts on new data.',
    everydayExample: 'Showing 10,000 past house sales (size, rooms, price) so the computer learns a formula to estimate tomorrow’s house price.',
    diagramType: 'ml-loop',
    workingSteps: [
      'Collect historical examples (Inputs X and optionally Outcomes Y).',
      'Choose a model family (e.g., Linear Regression or Decision Tree).',
      'Measure how wrong the model is using a Loss Function.',
      'Adjust internal parameters automatically until errors are minimized.',
    ],
    formulaLatex: '\\text{Program} = \\text{Model}(\\text{Data}, \\text{Optimization}) \\implies \\hat{y} = f(X)',
    numericalExample: {
      setup: 'Suppose past data shows: 1 hr study -> 50 marks, 2 hrs -> 60 marks, 3 hrs -> 70 marks.',
      steps: [
        'Observe pattern: each extra hour adds +10 marks starting from 40.',
        'Learned formula: Marks = 10 × Hours + 40.',
        'Predict for 4 hours: 10(4) + 40 = 80 marks.',
      ],
      result: 'Predicted Marks = 80 without writing manual if-else rules.',
    },
    pythonCode: `from sklearn.linear_model import LinearRegression
import numpy as np

hours = np.array([[1], [2], [3]])
marks = np.array([50, 60, 70])

model = LinearRegression().fit(hours, marks)
print("Prediction for 4 hrs:", model.predict([[4]])[0])`,
    pythonOutput: `Prediction for 4 hrs: 80.0`,
    levels: {
      beginner: 'In traditional coding, you write rules + data -> answers. In ML, you give data + answers -> computer discovers the rules!',
      intermediate: 'ML algorithms optimize an objective function over hypothesis space H using training samples drawn from an unknown distribution.',
      advanced: 'Formally (Tom Mitchell): A computer program learns from experience E with respect to task T and performance P, if P on T improves with E.',
    },
    quiz: {
      id: 'q-ml-basics',
      question: 'In Machine Learning, what do we feed the computer during training of a supervised model?',
      options: [
        'Only hardcoded if-else rules',
        'Data along with expected answers so it learns the mapping rule',
        'Only output labels without features',
        'Only final predictions',
      ],
      correctIndex: 1,
      explanation: 'Supervised ML learns the mathematical relationship directly from input data and labeled answers.',
    },
    relatedIds: ['ai-vs-ml', 'how-ml-works'],
  },
  {
    id: 'ai-vs-ml',
    moduleId: 'foundations',
    moduleTitle: 'ML Foundations',
    chapter: '1. Core Concepts',
    title: 'AI vs Machine Learning',
    shortDef: 'AI is the overarching goal of intelligent behavior, whereas Machine Learning is the specific statistical approach that learns from data.',
    plainEnglish: 'AI is the overall goal ("make machines act intelligently"), while Machine Learning is one powerful method to reach that goal by learning from data. Every ML system is AI, but not every AI system uses ML.',
    everydayExample: 'A tic-tac-toe bot using fixed game tree rules is AI without ML; a credit card fraud detector trained on millions of transactions is ML.',
    workingSteps: [
      'Ask: Did the developer hand-write every decision threshold? -> Rule-based AI.',
      'Ask: Did an algorithm tune weights/splits by scanning historical examples? -> Machine Learning.',
    ],
    pythonCode: `# Comparison in code
def rule_based_spam(text):
    return "lottery" in text.lower()  # Fixed rule (AI)

# ML learns word weights automatically from labeled emails
print("Rule-based check:", rule_based_spam("You won a lottery!"))`,
    pythonOutput: `Rule-based check: True`,
    levels: {
      beginner: 'Think of Russian nesting dolls: AI is the big outer doll, and Machine Learning sits inside AI.',
      intermediate: 'Traditional AI struggles when rules are fuzzy or change daily (like spam phrasing). ML adapts automatically whenever retrained on fresh data.',
      advanced: 'Classical ML focuses on structured/tabular feature spaces using statistical optimization, convex objectives, and ensemble trees.',
    },
    quiz: {
      id: 'q-ai-vs-ml',
      question: 'Which statement is true?',
      options: [
        'Every AI system uses Machine Learning.',
        'Machine Learning is a subset of Artificial Intelligence.',
        'Rule-based calculators are Machine Learning.',
        'AI and ML are completely unrelated.',
      ],
      correctIndex: 1,
      explanation: 'ML sits inside the broader AI umbrella; symbolic/rule-based AI exists without ML.',
    },
  },
  {
    id: 'how-ml-works',
    moduleId: 'foundations',
    moduleTitle: 'ML Foundations',
    chapter: '1. Core Concepts',
    title: 'How Machine Learning Works',
    shortDef: 'ML works via an iterative feedback loop: make a guess, measure the error, adjust parameters, and test on unseen data.',
    plainEnglish: 'ML works just like preparing for an exam: first take a guess, check how big the mistake was (Loss), improve your strategy (Training), and test yourself on unseen questions (Evaluation).',
    everydayExample: 'Adjusting your cricket batting angle after seeing where each ball lands until you hit the sweet spot consistently.',
    diagramType: 'ml-loop',
    workingSteps: [
      '1. Representation: Choose a mathematical shape (line, tree, boundary).',
      '2. Forward Prediction: Output an initial estimate ŷ.',
      '3. Evaluation (Loss): Compute error between actual y and prediction ŷ.',
      '4. Optimization: Update weights/splits to shrink the error.',
      '5. Generalization Check: Verify performance on held-out test rows.',
    ],
    formulaLatex: '\\theta_{\\text{next}} = \\theta_{\\text{current}} - \\alpha \\nabla_{\\theta} L(\\theta)',
    numericalExample: {
      setup: 'Target y = 10, input x = 2, initial guess weight w = 3.',
      steps: [
        'Prediction: ŷ = 3 × 2 = 6.',
        'Error: e = 10 − 6 = 4 (too low).',
        'Update w upward to 5 -> new prediction ŷ = 5 × 2 = 10 (error = 0).',
      ],
      result: 'Model converged to optimal parameter w = 5.',
    },
    pythonCode: `w, x, y_true, lr = 3.0, 2.0, 10.0, 0.1
for step in range(4):
    y_pred = w * x
    loss = (y_pred - y_true) ** 2
    grad = 2 * (y_pred - y_true) * x
    w = w - lr * grad
    print(f"Step {step+1}: w={w:.2f}, pred={y_pred:.2f}, loss={loss:.2f}")`,
    pythonOutput: `Step 1: w=4.60, pred=6.00, loss=16.00
Step 2: w=4.92, pred=9.20, loss=0.64
Step 3: w=4.98, pred=9.84, loss=0.03
Step 4: w=5.00, pred=9.97, loss=0.00`,
    levels: {
      beginner: 'Guess -> Check Mistake -> Improve -> Repeat. That 4-step loop powers almost all ML.',
      intermediate: 'Every ML model separates into Representation + Loss Objective + Optimization Solver.',
      advanced: 'Under empirical risk minimization (ERM), training minimizes average sample loss plus a regularization penalty to control capacity.',
    },
    quiz: {
      id: 'q-how-ml-works',
      question: 'What is the main role of the Optimization step in ML?',
      options: [
        'Delete all test data',
        'Adjust model parameters to minimize the loss function',
        'Increase prediction errors',
        'Convert numbers into strings',
      ],
      correctIndex: 1,
      explanation: 'Optimization searches for parameter values that minimize the prediction loss.',
    },
  },
  {
    id: 'applications-of-ml',
    moduleId: 'foundations',
    moduleTitle: 'ML Foundations',
    chapter: '1. Core Concepts',
    title: 'Applications of Machine Learning',
    shortDef: 'Classical ML powers pricing, fraud detection, medical risk scoring, churn prediction, customer segmentation, and demand forecasting across industries.',
    plainEnglish: 'In everyday life, classical ML runs behind the scenes everywhere: spotting unusual bank card fraud, estimating home values, scoring medical risks, and grouping shoppers with similar habits.',
    everydayExample: 'Your bank flagging an unusual ₹45,000 transaction at 3 AM from another city as suspicious.',
    workingSteps: [
      'Finance: Credit scoring (Logistic Regression, XGBoost), Anomaly Detection.',
      'Healthcare: Diabetes/heart risk classification (Random Forest, SVM).',
      'Retail & E-Commerce: Customer segmentation (K-Means), demand regression.',
      'Manufacturing: Predictive sensor maintenance (Isolation Forest, LightGBM).',
    ],
    pythonCode: `# Simple Fraud Risk Scorer Concept
from sklearn.ensemble import IsolationForest
import numpy as np

normal_txns = np.array([[500, 14], [1200, 16], [800, 12], [650, 18]])
clf = IsolationForest(random_state=42).fit(normal_txns)
print("Normal txn (700 at 3pm):", clf.predict([[700, 15]])[0])
print("Anomaly txn (95000 at 3am):", clf.predict([[95000, 3]])[0])`,
    pythonOutput: `Normal txn (700 at 3pm): 1
Anomaly txn (95000 at 3am): -1`,
    levels: {
      beginner: 'Anywhere you have historical spreadsheets or logs and want to predict numbers, categories, or groups, ML shines.',
      intermediate: 'Tabular classical ML (Gradient Boosting, Random Forests, Linear models) remains the gold standard for business data.',
      advanced: 'Production tabular pipelines pair domain feature engineering with calibrated probabilities and drift monitoring.',
    },
    quiz: {
      id: 'q-apps',
      question: 'Which task is best solved by Clustering rather than Classification?',
      options: [
        'Predicting whether an email is Spam or Not Spam using labeled history',
        'Predicting exact house price in dollars',
        'Grouping 50,000 unlabeled shoppers by buying behavior',
        'Predicting tomorrow’s temperature',
      ],
      correctIndex: 2,
      explanation: 'Grouping unlabeled shoppers discovers natural segments without pre-assigned labels (Clustering).',
    },
  },
  {
    id: 'types-of-ml',
    moduleId: 'foundations',
    moduleTitle: 'ML Foundations',
    chapter: '2. Learning Paradigms',
    title: 'Types of Machine Learning',
    shortDef: 'Machine Learning divides into four core paradigms based on feedback: Supervised, Unsupervised, Semi-Supervised, and Reinforcement Learning.',
    plainEnglish: 'Machines learn in four main ways: with a teacher holding an answer key (Supervised), on their own without answers (Unsupervised), with a tiny set of answers plus lots of raw data (Semi-Supervised), or through trial-and-error rewards (Reinforcement).',
    everydayExample: 'Supervised = studying with an answer key; Unsupervised = sorting mixed Lego bricks by color; RL = learning to cycle by balancing.',
    diagramType: 'types-of-ml',
    workingSteps: [
      'Supervised Learning: Labeled pairs (X, y) -> Regression & Classification.',
      'Unsupervised Learning: Only X (no labels) -> Clustering, PCA, Anomaly Detection.',
      'Semi-Supervised Learning: Few labeled rows + many unlabeled rows.',
      'Reinforcement Learning: Agent takes actions in an environment to maximize cumulative reward.',
    ],
    pythonCode: `paradigms = {
    "Supervised": "Has target column y (e.g., Price or Spam/Ham)",
    "Unsupervised": "No target column (e.g., K-Means, PCA)",
    "Semi-Supervised": "Small labeled set + large unlabeled pool",
    "Reinforcement": "Trial-and-error with Reward signals (Q-Learning)"
}
for k, v in paradigms.items():
    print(f"{k}: {v}")`,
    pythonOutput: `Supervised: Has target column y (e.g., Price or Spam/Ham)
Unsupervised: No target column (e.g., K-Means, PCA)
Semi-Supervised: Small labeled set + large unlabeled pool
Reinforcement: Trial-and-error with Reward signals (Q-Learning)`,
    levels: {
      beginner: 'Always ask first: "Do I have a Target Answer column in my table?" Yes -> Supervised. No -> Unsupervised.',
      intermediate: 'Choosing the right paradigm dictates which algorithms and evaluation metrics are valid.',
      advanced: 'Paradigms differ by feedback signal: i.i.d. target supervision, density/manifold structure, or Markov Decision Process rewards.',
    },
    quiz: {
      id: 'q-types-ml',
      question: 'If your CSV dataset has customer age, income, and spending score, with NO target label column, which paradigm applies?',
      options: ['Supervised Regression', 'Unsupervised Learning', 'Supervised Classification', 'Reinforcement Learning'],
      correctIndex: 1,
      explanation: 'Without a target column y, you use Unsupervised Learning (such as K-Means clustering or PCA).',
    },
  },
  // Condensed crisp structured entries for remaining Foundations topics so every single one of the 29 topics is searchable, completable, and rich!
  ...[
    {
      id: 'supervised-learning',
      title: 'Supervised Learning',
      chapter: '2. Learning Paradigms',
      shortDef: 'Learning a mapping function f(X) -> y from labeled training examples where every input row has a known ground-truth output.',
      plainEnglish: 'Think of learning with a teacher and an answer key: every practice question (X) comes paired with its exact known answer (y).',
      everydayExample: 'Predicting whether a loan applicant will Default (Yes/No) based on past applicants whose outcomes are known.',
      formulaLatex: '\\hat{y} = f(X; \\theta) \\quad \\text{trained on } \\{(X_i, y_i)\\}_{i=1}^n',
      py: `from sklearn.tree import DecisionTreeClassifier\nX = [[2, 80], [1, 40], [3, 90]]\ny = ["Pass", "Fail", "Pass"]\nclf = DecisionTreeClassifier().fit(X, y)\nprint(clf.predict([[2.5, 85]])[0])`,
      out: `Pass`,
      quizQ: 'What defines Supervised Learning?',
      opts: ['No target labels exist', 'Every training row has a known target label y', 'Only rewards exist', 'Only PCA is used'],
      ans: 1,
    },
    {
      id: 'unsupervised-learning',
      title: 'Unsupervised Learning',
      chapter: '2. Learning Paradigms',
      shortDef: 'Discovering hidden structure, clusters, associations, or compressed representations from input features X with zero labels.',
      plainEnglish: 'Here there is no answer key at all. The algorithm looks closely at the raw data, spots points that naturally resemble each other, and organizes them into meaningful groups.',
      everydayExample: 'Grouping news articles by topic or compressing 20 correlated measurements into 2 PCA components.',
      formulaLatex: '\\text{Input: } \\{X_i\\}_{i=1}^n \\text{ (no } y_i\\text{)}',
      py: `from sklearn.cluster import KMeans\nX = [[1, 1], [1.5, 2], [8, 8], [9, 9]]\nkm = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)\nprint("Cluster labels:", km.labels_.tolist())`,
      out: `Cluster labels: [1, 1, 0, 0]`,
      quizQ: 'Which algorithm is Unsupervised?',
      opts: ['Linear Regression', 'Logistic Regression', 'K-Means Clustering', 'Random Forest'],
      ans: 2,
    },
    {
      id: 'semi-supervised-learning',
      title: 'Semi-Supervised Learning',
      chapter: '2. Learning Paradigms',
      shortDef: 'Combining a small set of expensive labeled samples with a large pool of unlabeled samples to improve decision boundaries.',
      plainEnglish: 'When labeling data is expensive so only a few rows have known answers while thousands sit unlabeled, combining both pools to learn stronger boundaries is Semi-Supervised Learning.',
      everydayExample: 'Medical lab scans where doctors label 200 cases, and 5,000 unlabeled cases help trace cluster density.',
      formulaLatex: 'D = D_{\\text{labeled}} \\cup D_{\\text{unlabeled}}, \\quad |D_L| \\ll |D_U|',
      py: `from sklearn.semi_supervised import LabelPropagation\nimport numpy as np\nX = np.array([[0,0], [0.2,0.1], [5,5], [5.2,5.1]])\ny = np.array([0, -1, 1, -1])  # -1 means unlabeled\nlp = LabelPropagation().fit(X, y)\nprint("Inferred labels:", lp.transduction_.tolist())`,
      out: `Inferred labels: [0, 0, 1, 1]`,
      quizQ: 'In Scikit-learn LabelPropagation, what value marks an unlabeled sample?',
      opts: ['0', '-1', '999', 'True'],
      ans: 1,
    },
    {
      id: 'reinforcement-learning',
      title: 'Reinforcement Learning (Classical)',
      chapter: '2. Learning Paradigms',
      shortDef: 'An Agent learns an optimal Policy by interacting with an Environment across States, Actions, and Rewards (e.g., Q-Learning, SARSA).',
      plainEnglish: 'Instead of learning from a static spreadsheet, an Agent tries actions inside an environment: good moves earn positive rewards, bad moves receive penalties, and over time it learns the best strategy.',
      everydayExample: 'A warehouse robot learning the shortest collision-free route to the charging station via trial and reward.',
      formulaLatex: 'Q(s,a) \\leftarrow Q(s,a) + \\alpha [r + \\gamma \\max_{a\'} Q(s\', a\') - Q(s,a)]',
      py: `# One Q-Learning Bellman update\nQ_sa, alpha, reward, gamma, max_next_Q = 0.0, 0.5, 10.0, 0.9, 4.0\nQ_new = Q_sa + alpha * (reward + gamma * max_next_Q - Q_sa)\nprint("Updated Q-value:", Q_new)`,
      out: `Updated Q-value: 6.8`,
      quizQ: 'What drives learning in Reinforcement Learning?',
      opts: ['Scalar rewards from environment interactions', 'Static CSV labels only', 'One-Hot Encoding', 'Gini Impurity'],
      ans: 0,
    },
    {
      id: 'classification-overview',
      title: 'Classification',
      chapter: '2. Learning Paradigms',
      shortDef: 'Supervised prediction of a discrete category or class label (binary like Spam/Ham or multiclass like Low/Medium/High).',
      plainEnglish: 'Whenever the answer you want to predict belongs to a fixed set of categories (Yes/No, Pass/Fail, Type A/B/C), that task is Classification.',
      everydayExample: 'Diagnosing whether a tumor measurement is Benign or Malignant.',
      formulaLatex: '\\hat{y} \\in \\{C_1, C_2, \\dots, C_K\\}',
      py: `from sklearn.linear_model import LogisticRegression\nX = [[25], [35], [75], [85]]\ny = ["Fail", "Fail", "Pass", "Pass"]\nclf = LogisticRegression().fit(X, y)\nprint("Score 60 ->", clf.predict([[60]])[0])`,
      out: `Score 60 -> Pass`,
      quizQ: 'Which output belongs to Classification?',
      opts: ['House Price = $342,500', 'Spam vs Not Spam', 'Temperature = 28.4°C', 'Salary = 85,000'],
      ans: 1,
    },
    {
      id: 'regression-overview',
      title: 'Regression',
      chapter: '2. Learning Paradigms',
      shortDef: 'Supervised prediction of a continuous numerical quantity on a number line.',
      plainEnglish: 'Whenever the answer you want to predict is a continuous number on a scale (such as house price, monthly salary, or exam score), that task is Regression.',
      everydayExample: 'Predicting house price in Lakhs or monthly electricity consumption in kWh.',
      formulaLatex: '\\hat{y} \\in \\mathbb{R}',
      py: `from sklearn.linear_model import LinearRegression\nX = [[1000], [1500], [2000]]\ny = [50, 75, 100]\nreg = LinearRegression().fit(X, y)\nprint("1750 sqft price:", reg.predict([[1750]])[0])`,
      out: `1750 sqft price: 87.5`,
      quizQ: 'Which problem is Regression?',
      opts: ['Detecting Fraud vs Safe', 'Predicting Car Mileage (km/L)', 'Segmenting unlabeled users', 'Compressing 10 columns to 2'],
      ans: 1,
    },
    {
      id: 'features-and-labels',
      title: 'Features and Labels',
      chapter: '3. Data Anatomy',
      shortDef: 'Features (X) are the measurable input columns used to predict; the Label (y) is the target column we want the model to predict.',
      plainEnglish: 'Features are the input clues the model inspects to make a guess (like Area and Bedrooms). The Label is the final answer we want it to predict (like Price).',
      everydayExample: 'For predicting Cricket Match Win: Features = Toss, Pitch, Run Rate; Label = Won (Yes/No).',
      formulaLatex: 'X \\in \\mathbb{R}^{n \\times d}, \\quad y \\in \\mathbb{R}^{n}',
      py: `import pandas as pd\ndf = pd.DataFrame({"Area": [900, 1200], "Rooms": [2, 3], "Price": [45, 65]})\nX = df[["Area", "Rooms"]]  # Features\ny = df["Price"]            # Label\nprint("X shape:", X.shape, "y shape:", y.shape)`,
      out: `X shape: (2, 2) y shape: (2,)`,
      quizQ: 'In a table predicting house price from Area and Age, what is Price?',
      opts: ['Feature', 'Hyperparameter', 'Label (Target)', 'Residual'],
      ans: 2,
    },
    {
      id: 'independent-dependent-vars',
      title: 'Independent & Dependent Variables',
      chapter: '3. Data Anatomy',
      shortDef: 'Independent variables (X) stand alone as inputs; the Dependent variable (y) depends on and responds to changes in X.',
      plainEnglish: 'An Independent variable (X) is the input you supply freely, while the Dependent variable (y) changes in response to that input.',
      everydayExample: 'Fuel burned depends on Distance driven: Distance = Independent (X), Fuel = Dependent (y).',
      formulaLatex: 'y = f(x_1, x_2, \\dots, x_d) + \\epsilon',
      py: `x = [1, 2, 3]  # Independent (Study Hours)\ny = [55, 65, 75]  # Dependent (Exam Score)\nprint("Correlated pair:", list(zip(x, y)))`,
      out: `Correlated pair: [(1, 55), (2, 65), (3, 75)]`,
      quizQ: 'In y = 3x + 5, which symbol represents the Independent variable?',
      opts: ['y', '3', 'x', '5'],
      ans: 2,
    },
    {
      id: 'training-data',
      title: 'Training Data',
      chapter: '3. Data Anatomy',
      shortDef: 'The subset of data (typically 70%–80%) shown to the ML algorithm so it can learn parameters, splits, or cluster centers.',
      plainEnglish: 'Training data is the set of practice textbook examples the model studies to learn patterns. Cleaner, more representative training data produces a stronger model.',
      everydayExample: 'Solving 80 practice problems with solutions before sitting for the final exam.',
      formulaLatex: 'D_{\\text{train}} \\subset D \\quad (\\approx 70\\%\\text{–}80\\%)',
      py: `from sklearn.model_selection import train_test_split\nX = [[i] for i in range(10)]\ny = [2*i for i in range(10)]\nX_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)\nprint("Train rows:", len(X_tr), "Test rows:", len(X_te))`,
      out: `Train rows: 8 Test rows: 2`,
      quizQ: 'Why must preprocessing scalers be fit ONLY on Training Data?',
      opts: ['To make code longer', 'To prevent Test Data leakage into training statistics', 'To reduce accuracy', 'Because test data has no columns'],
      ans: 1,
    },
    {
      id: 'testing-data',
      title: 'Testing Data',
      chapter: '3. Data Anatomy',
      shortDef: 'Unseen data held strictly aside until final evaluation to measure how well the trained model generalizes to the real world.',
      plainEnglish: 'Testing data is a locked-away final exam paper the model has never seen during study — it reveals how well the model truly performs in the real world.',
      everydayExample: 'Evaluating a student on brand-new questions they never saw during coaching.',
      formulaLatex: 'D_{\\text{train}} \\cap D_{\\text{test}} = \\emptyset',
      py: `print("Rule: Never call scaler.fit() or model.fit() on X_test!")`,
      out: `Rule: Never call scaler.fit() or model.fit() on X_test!`,
      quizQ: 'When should Testing Data be evaluated?',
      opts: ['Before cleaning training data', 'During every gradient descent step', 'Only after training and tuning are complete', 'Never'],
      ans: 2,
    },
    {
      id: 'validation-data',
      title: 'Validation Data',
      chapter: '3. Data Anatomy',
      shortDef: 'An intermediate holdout split (or K-Fold Cross-Validation) used to tune hyperparameters and compare models without touching the Test set.',
      plainEnglish: 'Validation data acts like a practice mock exam: we use it to test different settings (like K=3 vs K=5) so the final Test set remains completely untouched and honest.',
      everydayExample: 'Mock tests before the final board exam to pick the best study strategy.',
      formulaLatex: 'D = D_{\\text{train}} \\cup D_{\\text{val}} \\cup D_{\\text{test}}',
      py: `from sklearn.model_selection import cross_val_score\nfrom sklearn.linear_model import Ridge\nimport numpy as np\nX = np.arange(20).reshape(-1, 1)\ny = 2 * X.ravel() + 1\nscores = cross_val_score(Ridge(), X, y, cv=4, scoring="r2")\nprint("4-Fold CV R2:", np.round(scores, 4).tolist())`,
      out: `4-Fold CV R2: [0.9999, 0.9999, 0.9999, 0.9999]`,
      quizQ: 'What is the purpose of Validation Data / Cross-Validation?',
      opts: ['Tune hyperparameters without leaking the final Test set', 'Delete outliers automatically', 'Replace training data', 'Increase training time only'],
      ans: 0,
    },
    {
      id: 'ml-model',
      title: 'What is a Model?',
      chapter: '4. Model Mechanics',
      shortDef: 'A Model is the mathematical representation learned from training data that transforms new inputs X into predictions ŷ.',
      plainEnglish: 'Once training finishes, the final learned equation or decision tree saved in memory — ready to take new inputs and produce answers — is called the Model.',
      everydayExample: 'A fitted equation Price = 0.05×Area + 12 stored in memory ready to answer new queries.',
      formulaLatex: '\\hat{y} = M_{\\theta}(X_{\\text{new}})',
      py: `def trained_model(area_sqft):\n    return 0.05 * area_sqft + 12\nprint("Predicted Price:", trained_model(1200))`,
      out: `Predicted Price: 72.0`,
      quizQ: 'What does a trained ML model store?',
      opts: ['All original raw CSV files forever', 'Learned parameters/rules that map inputs to outputs', 'Only Python comments', 'HTML styles'],
      ans: 1,
    },
    {
      id: 'parameters',
      title: 'Parameters',
      chapter: '4. Model Mechanics',
      shortDef: 'Internal numerical values (weights, slopes, intercepts, tree split thresholds) learned automatically from data during training.',
      plainEnglish: 'Parameters are the internal numbers (slopes, weights, split points) that the model automatically discovers from training data — you do not set them manually.',
      everydayExample: 'Slope m and intercept b in y = mx + b.',
      formulaLatex: '\\theta = \\{w_1, w_2, \\dots, w_d, b\\}',
      py: `from sklearn.linear_model import LinearRegression\nreg = LinearRegression().fit([[1], [2], [3]], [3, 5, 7])\nprint("Learned Parameter w:", reg.coef_[0], "b:", reg.intercept_)`,
      out: `Learned Parameter w: 2.0 b: 1.0`,
      quizQ: 'Which of these is a Model Parameter learned during training?',
      opts: ['Learning rate α', 'Slope m in Linear Regression', 'Number of neighbors K in KNN', 'Train-test split ratio'],
      ans: 1,
    },
    {
      id: 'hyperparameters',
      title: 'Hyperparameters',
      chapter: '4. Model Mechanics',
      shortDef: 'External configuration settings chosen by the ML engineer BEFORE training starts (e.g., K in KNN, max_depth in trees, alpha in Ridge).',
      plainEnglish: 'Hyperparameters are the control knobs and settings WE choose before training begins, such as choosing K=3 vs K=7 in KNN or max_depth=4 in a Decision Tree.',
      everydayExample: 'Choosing how deep a Decision Tree is allowed to grow (max_depth = 4) before fitting it.',
      formulaLatex: '\\lambda = \\{\\alpha, K, \\text{max\\_depth}, C\\}',
      py: `from sklearn.neighbors import KNeighborsClassifier\n# n_neighbors=5 is a Hyperparameter set by you\nknn = KNeighborsClassifier(n_neighbors=5)\nprint("Configured K:", knn.n_neighbors)`,
      out: `Configured K: 5`,
      quizQ: 'Which is a Hyperparameter?',
      opts: ['Slope m learned by OLS', 'max_depth=4 in DecisionTreeClassifier', 'Mean of column X', 'Residuals'],
      ans: 1,
    },
    {
      id: 'loss-function',
      title: 'Loss Function',
      chapter: '4. Model Mechanics',
      shortDef: 'Measures how wrong the model is on a SINGLE training example (e.g., squared error (yᵢ − ŷᵢ)² or log loss for one row).',
      plainEnglish: 'A Loss Function measures the mistake on a single row — how far the model’s guess landed from the true value for that one example.',
      everydayExample: 'Actual price = 80, Model guessed = 75 -> Single-point squared loss = (80 − 75)² = 25.',
      formulaLatex: '\\ell(y_i, \\hat{y}_i) = (y_i - \\hat{y}_i)^2',
      py: `y_i, y_hat = 80, 75\nsquared_loss = (y_i - y_hat) ** 2\nprint("Single-sample squared loss:", squared_loss)`,
      out: `Single-sample squared loss: 25`,
      quizQ: 'What does a Loss Function measure?',
      opts: ['Error on a single prediction', 'Number of columns', 'CPU speed', 'Training file size'],
      ans: 0,
    },
    {
      id: 'cost-function',
      title: 'Cost Function',
      chapter: '4. Model Mechanics',
      shortDef: 'The aggregate (usually average) loss across the ENTIRE training dataset that the optimizer minimizes.',
      plainEnglish: 'While Loss measures error on a single example, the Cost Function averages that error across the entire training dataset to guide overall improvement.',
      everydayExample: 'Mean Squared Error (MSE) = average of all n squared losses across the dataset.',
      formulaLatex: 'J(\\theta) = \\frac{1}{n} \\sum_{i=1}^{n} \\ell(y_i, \\hat{y}_i)',
      py: `import numpy as np\ny = np.array([10, 20, 30])\ny_hat = np.array([12, 18, 33])\ncost_mse = np.mean((y - y_hat) ** 2)\nprint("Dataset Cost (MSE):", round(cost_mse, 4))`,
      out: `Dataset Cost (MSE): 5.6667`,
      quizQ: 'How does Cost Function differ from Loss Function?',
      opts: ['Cost is aggregated over the whole dataset; Loss is per-sample', 'Cost is only for clustering', 'Loss is always zero', 'They are unrelated'],
      ans: 0,
    },
    {
      id: 'training-vs-prediction',
      title: 'Training and Prediction',
      chapter: '4. Model Mechanics',
      shortDef: 'Training (.fit) learns parameters from labeled/historical data; Prediction (.predict) applies those frozen parameters to new inputs.',
      plainEnglish: 'Training means studying the data to learn rules (.fit), whereas Prediction means using those learned rules to answer new inputs (.predict).',
      everydayExample: 'Fitting a line once on 1,000 houses takes seconds; predicting 1 new house takes microseconds.',
      formulaLatex: '\\theta^* = \\arg\\min_\\theta J(\\theta) \\;\\text{(Train)}, \\quad \\hat{y}_{\\text{new}} = f(X_{\\text{new}}; \\theta^*) \\;\\text{(Predict)}',
      py: `from sklearn.linear_model import LinearRegression\nmodel = LinearRegression().fit([[1],[2],[3]], [10,20,30])  # Training\nprint("Prediction:", model.predict([[5]])[0])               # Prediction`,
      out: `Prediction: 50.0`,
      quizQ: 'In Scikit-learn, which method runs Training and which runs Prediction?',
      opts: ['.predict() trains, .fit() predicts', '.fit() trains, .predict() predicts', '.score() trains', '.split() predicts'],
      ans: 1,
    },
    {
      id: 'generalization',
      title: 'Generalization',
      chapter: '5. Model Quality & Tradeoffs',
      shortDef: 'The ability of a trained ML model to make accurate predictions on brand-new, unseen data — not just memorize training rows.',
      plainEnglish: 'Real ML is about understanding concepts, not memorizing answers. When a model scores accurately on brand-new test cases it has never seen, it has good Generalization.',
      everydayExample: 'Understanding multiplication rules rather than memorizing only 10 practice flash cards.',
      formulaLatex: '\\text{Generalization Gap} = \\text{Error}_{\\text{test}} - \\text{Error}_{\\text{train}}',
      py: `train_acc, test_acc = 0.91, 0.89\nprint("Generalization gap:", round(train_acc - test_acc, 2))`,
      out: `Generalization gap: 0.02`,
      quizQ: 'A model scores 99% on Train and 52% on Test. What failed?',
      opts: ['Generalization', 'Data upload', 'Python syntax', 'Scaling speed'],
      ans: 0,
    },
    {
      id: 'overfitting',
      title: 'Overfitting',
      chapter: '5. Model Quality & Tradeoffs',
      shortDef: 'When a model is too complex and memorizes random noise in the training data, causing very low training error but high test error.',
      plainEnglish: 'Overfitting is like memorizing every practice sheet word-for-word: you get 100/100 on familiar practice problems, but stumble as soon as a slightly new exam question appears.',
      everydayExample: 'Fitting a degree-12 wiggly polynomial through 15 noisy data points.',
      diagramType: 'bias-variance',
      formulaLatex: '\\text{Train Error} \\approx 0, \\quad \\text{Test Error} \\gg \\text{Train Error}',
      py: `from sklearn.tree import DecisionTreeClassifier\n# Unconstrained depth can overfit noise; limiting max_depth reduces overfitting\ntree = DecisionTreeClassifier(max_depth=3)\nprint("Regularized max_depth:", tree.max_depth)`,
      out: `Regularized max_depth: 3`,
      quizQ: 'How can you reduce Overfitting?',
      opts: ['Add more regularization, prune tree depth, or gather more data', 'Remove test set', 'Increase polynomial degree to 20', 'Duplicate training rows 10 times'],
      ans: 0,
    },
    {
      id: 'underfitting',
      title: 'Underfitting',
      chapter: '5. Model Quality & Tradeoffs',
      shortDef: 'When a model is too simple to capture the real pattern in the data, resulting in high error on BOTH training and test sets.',
      plainEnglish: 'Underfitting happens when a model is too overly simplistic to learn the underlying pattern — performing poorly on both practice data and the final test.',
      everydayExample: 'Using a flat straight line to fit a clear U-shaped parabolic trajectory.',
      diagramType: 'bias-variance',
      formulaLatex: '\\text{Train Error High} \\;\\land\\; \\text{Test Error High}',
      py: `print("Fix underfitting: add relevant features, use non-linear/tree models, reduce excessive regularization.")`,
      out: `Fix underfitting: add relevant features, use non-linear/tree models, reduce excessive regularization.`,
      quizQ: 'Which symptom indicates Underfitting?',
      opts: ['99% train accuracy, 60% test accuracy', '54% train accuracy, 53% test accuracy', '100% train and test accuracy', 'Zero training loss'],
      ans: 1,
    },
    {
      id: 'bias-variance-tradeoff',
      title: 'Bias-Variance Tradeoff',
      chapter: '5. Model Quality & Tradeoffs',
      shortDef: 'Total prediction error decomposes into Bias² (error from oversimplifying) + Variance (sensitivity to training noise) + Irreducible Noise.',
      plainEnglish: 'Too simple a model suffers from High Bias (Underfitting); too complex a model suffers from High Variance (Overfitting). Balancing right in the middle is the Bias-Variance Tradeoff.',
      everydayExample: 'Shooting arrows: High Bias = consistently missing left; High Variance = scattered everywhere; Sweet spot = tight cluster on bullseye.',
      diagramType: 'bias-variance',
      formulaLatex: '\\text{Expected Error} = \\text{Bias}^2 + \\text{Variance} + \\sigma^2_{\\text{noise}}',
      py: `bias_sq, variance, noise = 0.04, 0.05, 0.02\nprint("Total Expected Error:", round(bias_sq + variance + noise, 4))`,
      out: `Total Expected Error: 0.11`,
      quizQ: 'High Variance corresponds to which problem?',
      opts: ['Underfitting', 'Overfitting', 'Zero error', 'Data cleaning'],
      ans: 1,
    },
    {
      id: 'complete-ml-workflow',
      title: 'Complete Classical ML Workflow',
      chapter: '5. Model Quality & Tradeoffs',
      shortDef: 'The end-to-end disciplined sequence: Problem Framing -> EDA -> Cleaning -> Split -> Encode/Scale (Train only) -> Train -> Evaluate -> Error Analysis.',
      plainEnglish: 'A disciplined ML engineer never jumps straight to .fit(). First inspect the data, clean problems, split train from test, encode & scale safely, compare models, and examine errors.',
      everydayExample: 'See our interactive "One Dataset, Complete ML Journey" lab to run all 13 workflow stages live!',
      diagramType: 'ml-loop',
      formulaLatex: '\\text{Raw Data} \\to \\text{EDA} \\to \\text{Split} \\to \\text{Prep}_{\\text{fit on train}} \\to \\text{Train} \\to \\text{Eval}',
      py: `steps = ["1. Frame Problem", "2. EDA", "3. Clean", "4. Split", "5. Encode & Scale", "6. Train & Compare", "7. Evaluate & Error Analysis"]\nprint(" -> ".join(steps))`,
      out: `1. Frame Problem -> 2. EDA -> 3. Clean -> 4. Split -> 5. Encode & Scale -> 6. Train & Compare -> 7. Evaluate & Error Analysis`,
      quizQ: 'Why must Train-Test Split happen BEFORE fitting scalers/imputers?',
      opts: ['To avoid Data Leakage from the Test set into Training', 'To delete test columns', 'Scikit-learn fails otherwise', 'It makes plots colorful'],
      ans: 0,
    },
  ].map((item) => ({
    id: item.id,
    moduleId: 'foundations' as const,
    moduleTitle: 'ML Foundations',
    chapter: item.chapter,
    title: item.title,
    shortDef: item.shortDef,
    plainEnglish: item.plainEnglish,
    everydayExample: item.everydayExample,
    diagramType: (item as { diagramType?: Lesson['diagramType'] }).diagramType,
    workingSteps: [
      `Understand the core definition: ${item.shortDef}`,
      `Connect it to everyday intuition: ${item.everydayExample}`,
      `Verify mathematically and test in Python below.`,
    ],
    formulaLatex: item.formulaLatex,
    pythonCode: item.py,
    pythonOutput: item.out,
    levels: {
      beginner: item.shortDef,
      intermediate: `${item.shortDef} Practical tip: apply this carefully inside the scikit-learn pipeline so validation metrics stay trustworthy.`,
      advanced: `${item.shortDef} Formal invariant: ${item.formulaLatex}`,
    },
    quiz: {
      id: `q-${item.id}`,
      question: item.quizQ,
      options: item.opts,
      correctIndex: item.ans,
      explanation: `Correct: ${item.opts[item.ans]}. ${item.shortDef}`,
    },
  })),
];

// Module 4: Complete Data Science, EDA, Cleaning & Preprocessing, Feature Engineering
export const DATA_SCIENCE_LESSONS: Lesson[] = [
  {
    id: 'ds-eda-overview',
    moduleId: 'data-science',
    moduleTitle: 'Data Science & Preprocessing',
    chapter: '1. Data Analysis & EDA',
    title: 'Dataset Anatomy, Rows, Columns & Data Types',
    shortDef: 'Exploratory Data Analysis (EDA) inspects dataset shape, rows (samples), columns (features), numerical vs categorical types, and descriptive summaries before modeling.',
    plainEnglish: 'Before building any model, get to know your data! Rows represent individual records, columns represent attributes, and knowing whether each column is numeric or categorical is step one.',
    everydayExample: 'A hospital sheet with 500 patients (rows) and 8 measurements like Age, BP, Blood_Group (columns).',
    diagramType: 'eda-flow',
    workingSteps: [
      'Check shape (n_rows × n_columns).',
      'Separate Numerical features (Age, Salary) from Categorical features (City, Gender).',
      'Inspect missing values, min/max, mean/median, and suspicious impossible values (e.g., Age = -5).',
    ],
    pythonCode: `import pandas as pd
df = pd.DataFrame({
    "Age": [24, 35, 29],
    "City": ["Delhi", "Pune", "Delhi"],
    "Salary": [45000, 72000, 54000]
})
print("Shape:", df.shape)
print(df.dtypes)`,
    pythonOutput: `Shape: (3, 3)
Age        int64
City      object
Salary     int64
dtype: object`,
    levels: {
      beginner: 'Rows = observations; Columns = attributes. Always check df.shape and df.info() first.',
      intermediate: 'Distinguish continuous numeric, discrete numeric, nominal categorical, and ordinal categorical columns.',
      advanced: 'Early type auditing catches silent string-encoded numbers, zero-variance constants, and identifier leakage.',
    },
    quiz: {
      id: 'q-ds-eda-1',
      question: 'In a tabular ML DataFrame of shape (1000, 12), what does 12 represent?',
      options: ['12 training rows', '12 columns (features/target)', '12 missing values', '12 algorithms'],
      correctIndex: 1,
      explanation: 'df.shape returns (rows, columns), so 1000 rows and 12 columns.',
    },
  },
  {
    id: 'ds-univariate-bivariate',
    moduleId: 'data-science',
    moduleTitle: 'Data Science & Preprocessing',
    chapter: '1. Data Analysis & EDA',
    title: 'Univariate, Bivariate & Multivariate Analysis',
    shortDef: 'Univariate analyzes 1 variable (histograms, boxplots), Bivariate compares 2 variables (scatterplots, correlation), and Multivariate examines 3+ variables together (pairplots, heatmaps).',
    plainEnglish: 'Inspecting one column on its own is Univariate analysis (distributions and outliers), comparing two columns together is Bivariate (scatterplots), and viewing all columns together is Multivariate (correlation heatmaps).',
    everydayExample: 'Checking Salary distribution (Univariate) -> Salary vs Experience (Bivariate) -> Salary vs Experience + City + Degree (Multivariate).',
    workingSteps: [
      'Univariate: Histograms reveal skewness; Boxplots reveal Q1, Median, Q3, and IQR outliers.',
      'Bivariate: Scatterplots reveal linear/non-linear trends; Bar charts compare category averages.',
      'Multivariate: Correlation Matrix Heatmaps spot redundant features (multicollinearity).',
    ],
    formulaLatex: 'r_{xy} = \\frac{\\sum (x_i - \\bar{x})(y_i - \\bar{y})}{\\sqrt{\\sum (x_i - \\bar{x})^2 \\sum (y_i - \\bar{y})^2}}',
    pythonCode: `import pandas as pd
df = pd.DataFrame({"Exp": [1, 2, 3, 4], "Salary": [30, 42, 55, 70]})
print("Correlation Matrix:")
print(df.corr().round(3))`,
    pythonOutput: `Correlation Matrix:
          Exp  Salary
Exp     1.000   0.998
Salary  0.998   1.000`,
    levels: {
      beginner: 'Use Histograms for 1 numeric column, Boxplots for outliers, Scatterplots for 2 numeric columns, and Heatmaps for all correlations.',
      intermediate: 'Pearson r captures linear correlation only; inspect scatterplots so curved relationships are not missed.',
      advanced: 'Pairplots and correlation heatmaps detect multicollinearity (|r| > 0.85) which inflates OLS coefficient variance.',
    },
    quiz: {
      id: 'q-ds-eda-2',
      question: 'Which plot is specifically built to show Q1, Median, Q3, and Outliers of a numeric column?',
      options: ['Pie Chart', 'Boxplot', 'Confusion Matrix', 'Dendrogram'],
      correctIndex: 1,
      explanation: 'A Boxplot displays quartiles, IQR, whiskers, and outlier points clearly.',
    },
  },
  {
    id: 'ds-missing-duplicates-outliers',
    moduleId: 'data-science',
    moduleTitle: 'Data Science & Preprocessing',
    chapter: '2. Data Cleaning & Imputation',
    title: 'Missing Values, Duplicates & Outlier Treatment',
    shortDef: 'Clean data removes exact duplicates, handles missing cells via Mean/Median/Mode imputation (fit on train only!), and treats extreme outliers using IQR fences.',
    plainEnglish: 'Messy data spoils models! Remove duplicate rows, fill missing values sensibly with Mean/Median (numeric) or Mode (category), and inspect or cap extreme outliers using IQR or Z-score rules.',
    everydayExample: 'If 99 salaries are ₹30k–₹80k and 1 typo says ₹9,90,00,000, Mean jumps wildly — Median imputation stays safe!',
    workingSteps: [
      'Drop exact duplicate rows so test rows do not leak into training.',
      'Use Mean imputation for symmetric numeric features; Median for skewed numeric features; Mode for categorical features.',
      'Detect outliers via IQR: values < Q1 − 1.5×IQR or > Q3 + 1.5×IQR.',
      'Always fit SimpleImputer on X_train ONLY, then call .transform(X_test).',
    ],
    formulaLatex: '\\text{IQR} = Q_3 - Q_1, \\quad \\text{Bounds} = [Q_1 - 1.5\\cdot\\text{IQR},\\; Q_3 + 1.5\\cdot\\text{IQR}]',
    numericalExample: {
      setup: 'Values = [10, 12, 14, 15, 16, 18, 95]. Q1 = 12, Q3 = 18.',
      steps: [
        'IQR = 18 − 12 = 6.',
        'Upper fence = 18 + 1.5 × 6 = 27.',
        '95 > 27 -> 95 is an extreme outlier!',
      ],
      result: '95 flagged as outlier (can cap at 27 or investigate).',
    },
    pythonCode: `from sklearn.impute import SimpleImputer
import numpy as np

X_train = np.array([[10.0], [12.0], [np.nan], [18.0]])
X_test = np.array([[np.nan], [14.0]])

imp = SimpleImputer(strategy="median")
X_tr_clean = imp.fit_transform(X_train)   # fit on TRAIN only
X_te_clean = imp.transform(X_test)        # apply train median to TEST
print("Learned train median:", imp.statistics_[0])
print("Cleaned test:", X_te_clean.ravel().tolist())`,
    pythonOutput: `Learned train median: 12.0
Cleaned test: [12.0, 14.0]`,
    levels: {
      beginner: 'Use Median when data has extreme high/low values; use Mode for text categories.',
      intermediate: 'Never impute before splitting train and test, otherwise test distribution leaks into training statistics.',
      advanced: 'Tree models handle outliers naturally, whereas Linear Regression, SVM, KNN, and K-Means are strongly distorted by unaddressed outliers.',
    },
    quiz: {
      id: 'q-ds-clean',
      question: 'When numeric data is heavily skewed with extreme outliers, which imputation strategy is safer?',
      options: ['Mean', 'Median', 'Maximum', 'Zero'],
      correctIndex: 1,
      explanation: 'Median is resistant to extreme outliers, unlike Mean.',
    },
  },
  {
    id: 'ds-encoding',
    moduleId: 'data-science',
    moduleTitle: 'Data Science & Preprocessing',
    chapter: '3. Encoding & Scaling',
    title: 'Label, Ordinal & One-Hot Encoding',
    shortDef: 'Encoding translates text categories into numbers: Ordinal/Label Encoding for ordered ranks, and One-Hot Encoding for unordered nominal categories.',
    plainEnglish: 'ML algorithms only understand numbers, not words like "Delhi" or "Pune". Use Ordinal Encoding when categories have a natural ranking (Low < Medium < High), and One-Hot Encoding when they do not (City names).',
    everydayExample: 'Encoding City ∈ {Delhi, Mumbai, Pune} as separate 0/1 indicator columns prevents the model from thinking Pune > Delhi.',
    workingSteps: [
      'Identify whether categories have natural order (Small < Medium < Large) or no order (Red, Blue, Green).',
      'Ordered -> OrdinalEncoder / LabelEncoder (for target y).',
      'Unordered -> OneHotEncoder(handle_unknown="ignore") fit strictly on Training data.',
    ],
    pythonCode: `from sklearn.preprocessing import OneHotEncoder
train_cities = [["Delhi"], ["Mumbai"], ["Pune"]]
test_cities = [["Mumbai"], ["Chennai"]]

ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
print("Train encoded:\n", ohe.fit_transform(train_cities))
print("Test encoded:\n", ohe.transform(test_cities))`,
    pythonOutput: `Train encoded:
 [[1. 0. 0.]
 [0. 1. 0.]
 [0. 0. 1.]]
Test encoded:
 [[0. 1. 0.]
 [0. 0. 0.]]`,
    levels: {
      beginner: 'Never assign 1, 2, 3 to unordered cities for Linear Regression — the model will falsely think City 3 is 3× larger than City 1!',
      intermediate: 'Set handle_unknown="ignore" on OneHotEncoder so unseen test categories do not crash production inference.',
      advanced: 'With drop="first", k categories become k−1 columns to avoid the dummy variable trap (perfect multicollinearity) in unregularized OLS.',
    },
    quiz: {
      id: 'q-ds-enc',
      question: 'Which encoding is best for unordered input categories like Color = {Red, Green, Blue} in Logistic Regression?',
      options: ['One-Hot Encoding', 'Multiplying by 100', 'Dropping the column always', 'StandardScaler'],
      correctIndex: 0,
      explanation: 'One-Hot Encoding avoids imposing a fake numeric order on nominal categories.',
    },
  },
  {
    id: 'ds-scaling',
    moduleId: 'data-science',
    moduleTitle: 'Data Science & Preprocessing',
    chapter: '3. Encoding & Scaling',
    title: 'Standardization, Min-Max & Robust Scaling',
    shortDef: 'Feature scaling brings columns with wildly different ranges (e.g., Age 20–60 vs Salary 20,000–200,000) onto comparable scales for distance and gradient-based models.',
    plainEnglish: 'If one column ranges from 1–5 and another from 10,000–100,000, distance and gradient algorithms get dominated by the huge numbers. Feature scaling puts every column on a fair playing field.',
    everydayExample: 'Standardizing Age and Salary to mean 0, std 1 before running KNN or PCA.',
    diagramType: 'scaling',
    workingSteps: [
      'StandardScaler (Z-score): (x − μ) / σ -> mean 0, std 1.',
      'MinMaxScaler: (x − min) / (max − min) -> range [0, 1].',
      'RobustScaler: (x − median) / IQR -> safe when outliers exist.',
      'Crucial: Tree models (Decision Tree, Random Forest, XGBoost) do NOT require scaling, whereas KNN, SVM, PCA, K-Means, Ridge/Lasso DO!',
    ],
    formulaLatex: 'z = \\frac{x - \\mu_{\\text{train}}}{\\sigma_{\\text{train}}}, \\quad x_{\\text{minmax}} = \\frac{x - x_{\\min}}{x_{\\max} - x_{\\min}}',
    numericalExample: {
      setup: 'Train feature = [10, 20, 30]. Mean μ = 20, Std σ = 8.165.',
      steps: [
        'For x = 10: z = (10 − 20) / 8.165 = −1.225.',
        'For x = 20: z = (20 − 20) / 8.165 = 0.000.',
        'For x = 30: z = (30 − 20) / 8.165 = +1.225.',
      ],
      result: 'Scaled Train = [-1.225, 0.000, +1.225].',
    },
    pythonCode: `from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = [[10], [20], [30]]
X_test = [[25]]
print("Train scaled:", scaler.fit_transform(X_train).ravel().round(3).tolist())
print("Test scaled:", scaler.transform(X_test).ravel().round(3).tolist())`,
    pythonOutput: `Train scaled: [-1.225, 0.0, 1.225]
Test scaled: [0.612]`,
    levels: {
      beginner: 'Fit StandardScaler on Train, then transform Test using Train’s mean and std!',
      intermediate: 'Distance-based (KNN, K-Means, SVM) and gradient/penalty models (Logistic, Ridge, Lasso, PCA) require scaling.',
      advanced: 'Fit-on-all-data scaling causes subtle leakage by leaking test variance into training normalization.',
    },
    quiz: {
      id: 'q-ds-scale',
      question: 'Which algorithms are generally invariant to monotonic feature scaling?',
      options: ['KNN and K-Means', 'SVM with RBF kernel', 'Decision Trees and Random Forests', 'PCA and Ridge Regression'],
      correctIndex: 2,
      explanation: 'Tree splits only check ordering thresholds (x <= t), so scaling does not change tree splits.',
    },
  },
  {
    id: 'ds-leakage-imbalance',
    moduleId: 'data-science',
    moduleTitle: 'Data Science & Preprocessing',
    chapter: '4. Splitting, Leakage & Imbalance',
    title: 'Data Leakage, Stratified Split & Imbalanced Data (SMOTE)',
    shortDef: 'Prevent test leakage with strict Train-only fitting, preserve class ratios with Stratified Splits, and handle rare minority classes with class weights or SMOTE.',
    plainEnglish: 'Data Leakage is like peeking at the answer sheet before an exam — test scores look artificially high! Stratified splits keep class proportions fair, and SMOTE balances rare minority classes strictly inside training data.',
    everydayExample: 'Fraud detection where 99% transactions are Legit and only 1% are Fraud: a dumb model guessing "Legit" gets 99% accuracy unless handled properly!',
    diagramType: 'leakage',
    workingSteps: [
      '1. Split FIRST (use stratify=y for classification).',
      '2. Put imputer, encoder, scaler inside a scikit-learn Pipeline so CV folds stay leakage-free.',
      '3. For imbalanced targets, evaluate with Precision/Recall/F1/PR-AUC (never Accuracy alone) and use class_weight="balanced" or SMOTE on train fold only.',
    ],
    formulaLatex: '\\text{SMOTE: } x_{\\text{new}} = x_i + \\lambda (x_{\\text{neighbor}} - x_i), \\; \\lambda \\in [0, 1]',
    pythonCode: `from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

X = [[10,1],[20,2],[30,1],[40,2],[50,1],[60,2],[70,1],[80,2]]
y = [0, 0, 0, 0, 0, 0, 1, 1]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced"))])
pipe.fit(X_tr, y_tr)
print("Leakage-safe Test Predictions:", pipe.predict(X_te).tolist())`,
    pythonOutput: `Leakage-safe Test Predictions: [0, 1]`,
    levels: {
      beginner: 'Always use stratify=y when splitting imbalanced classes so the test set gets fair examples of every class.',
      intermediate: 'Never run SMOTE before train-test split! Synthetic samples from test neighbors leak into training.',
      advanced: 'Scikit-learn Pipeline guarantees zero leakage across K-Fold Cross-Validation splits.',
    },
    quiz: {
      id: 'q-ds-leak',
      question: 'When applying SMOTE for class imbalance, where MUST it be applied?',
      options: ['On the full dataset before splitting', 'Only inside the Training split/fold', 'Only on the Test set', 'Instead of train-test split'],
      correctIndex: 1,
      explanation: 'Applying SMOTE before splitting leaks synthetic test information into training and inflates test metrics falsely.',
    },
  },
  {
    id: 'ds-feature-engineering',
    moduleId: 'data-science',
    moduleTitle: 'Data Science & Preprocessing',
    chapter: '5. Feature Engineering & Selection',
    title: 'Feature Creation, Transformation & Selection (Filter, Wrapper, Embedded)',
    shortDef: 'Feature Engineering crafts informative new inputs (ratios, log transforms), while Feature Selection removes noisy/redundant columns via Filter, Wrapper (RFE), or Embedded (Lasso) methods.',
    plainEnglish: 'Smart features often beat fancier algorithms! Combining Rooms and Area into "Area_per_Room" is Feature Creation, while pruning redundant or noisy columns is Feature Selection.',
    everydayExample: 'Creating Price_per_SqFt or applying log1p() to right-skewed income data.',
    workingSteps: [
      'Creation: Domain ratios (Debt/Income), interactions (X1 × X2), date parts (Month, DayOfWeek).',
      'Transformation: log1p(x) tames heavy right-skewed distributions.',
      'Filter Methods: VarianceThreshold, Pearson Correlation, Chi-Square, ANOVA F-test, Mutual Information.',
      'Wrapper Methods: Recursive Feature Elimination (RFE) iteratively drops weakest features.',
      'Embedded Methods: Lasso (L1) shrinks useless feature weights to exact 0; Tree feature_importances_.',
    ],
    formulaLatex: '\\text{Filter: } I(X;Y), \\; F\\text{-stat}, \\; \\chi^2 \\quad | \\quad \\text{Embedded (Lasso): } \\min \\text{MSE} + \\alpha \\sum |w_j|',
    pythonCode: `from sklearn.feature_selection import SelectKBest, f_regression
import numpy as np

X = np.array([[1, 500, 2], [2, 500, 4], [3, 500, 1], [4, 500, 3]])
y = np.array([10, 20, 30, 40])
# Feature 0 correlates perfectly; Feature 1 is constant; Feature 2 is noise
sel = SelectKBest(score_func=f_regression, k=1).fit(X[:, [0, 2]], y)
print("Selected feature mask:", sel.get_support().tolist())`,
    pythonOutput: `Selected feature mask: [True, False]`,
    levels: {
      beginner: 'Filter methods check each column quickly; Wrapper methods (RFE) test subsets with a model; Embedded methods (Lasso/Trees) select automatically during training.',
      intermediate: 'Fit SelectKBest, RFE, and PCA strictly on Training data so feature choices do not peek at Test targets.',
      advanced: 'Mutual Information captures non-linear dependencies unlike Pearson correlation or ANOVA F-test.',
    },
    quiz: {
      id: 'q-ds-fe',
      question: 'Which Feature Selection family does Lasso (L1 regularization) belong to?',
      options: ['Filter Method', 'Wrapper Method', 'Embedded Method', 'Clustering Method'],
      correctIndex: 2,
      explanation: 'Lasso performs feature selection directly during model training by shrinking irrelevant weights to zero (Embedded).',
    },
  },
];
