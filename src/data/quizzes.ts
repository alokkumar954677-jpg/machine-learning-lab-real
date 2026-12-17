import { QuizQuestion } from '../types';

export interface PracticeDeck {
  id: string;
  title: string;
  description: string;
  questions: QuizQuestion[];
}

export const PRACTICE_DECKS: PracticeDeck[] = [
  {
    id: 'deck-foundations',
    title: 'Chapter Test 1: ML Foundations & Workflow',
    description: 'Conceptual questions on Supervised vs Unsupervised learning, Bias-Variance, Leakage, and Splits.',
    questions: [
      {
        id: 'pt-f1',
        kind: 'conceptual',
        topicTag: 'ML Foundations',
        question: 'A model achieves 99.4% training accuracy and 58.2% test accuracy. What is the primary diagnosis?',
        options: ['Underfitting (High Bias)', 'Overfitting (High Variance)', 'Data is perfectly generalized', 'Feature scaling is unnecessary'],
        correctIndex: 1,
        explanation: 'A massive gap between near-perfect training performance and poor unseen test performance is classic Overfitting.',
      },
      {
        id: 'pt-f2',
        kind: 'conceptual',
        topicTag: 'Data Leakage',
        question: 'You apply StandardScaler().fit_transform(X) on the entire dataset BEFORE train_test_split(). Why is this wrong?',
        options: [
          'Scikit-learn throws a TypeError',
          'Test set mean and standard deviation leak into the training transformation',
          'StandardScaler deletes categorical columns',
          'It turns regression into classification',
        ],
        correctIndex: 1,
        explanation: 'All learned preprocessing statistics (mean, std, median, categories, PCA axes) must be fit strictly on Training data.',
      },
      {
        id: 'pt-f3',
        kind: 'algorithm-id',
        topicTag: 'Task Selection',
        question: 'You have 40,000 customer rows (Age, Income, Visits) with NO target column. Which task applies?',
        options: ['Logistic Regression', 'K-Means Clustering', 'Ridge Regression', 'ROC AUC Evaluation'],
        correctIndex: 1,
        explanation: 'Without target labels, Unsupervised Clustering (like K-Means) discovers natural segments.',
      },
      {
        id: 'pt-f4',
        kind: 'conceptual',
        topicTag: 'Hyperparameters',
        question: 'Which pair consists ONLY of Hyperparameters (not learned parameters)?',
        options: ['Slope m and Intercept b', 'K in KNN and max_depth in Decision Tree', 'Tree leaf means and SVM support vectors', 'PCA eigenvectors and means'],
        correctIndex: 1,
        explanation: 'K and max_depth are set by the engineer before training; slopes, means, and eigenvectors are learned from data.',
      },
    ],
  },
  {
    id: 'deck-math-numerical',
    title: 'Chapter Test 2: Step-by-Step Numericals & Formulas',
    description: 'Practice solving Linear Regression, Sigmoid, Gradient Descent, Gini, Bayes, and Evaluation metrics by hand.',
    questions: [
      {
        id: 'pt-m1',
        kind: 'numerical',
        topicTag: 'Linear Regression',
        question: 'Given X = [1, 2, 3] and Y = [4, 7, 10], what are slope m and intercept b in OLS Linear Regression?',
        options: ['m = 2, b = 2', 'm = 3, b = 1', 'm = 1, b = 3', 'm = 3, b = 4'],
        correctIndex: 1,
        explanation: 'x̄=2, ȳ=7; Num = (-1)(-3)+0+1(3)=6; Den = 1+0+1=2 → m=6/2=3; b = 7 − 3(2) = 1.',
      },
      {
        id: 'pt-m2',
        kind: 'numerical',
        topicTag: 'Gradient Descent',
        question: 'For cost J(w) = (w − 4)², starting at w = 6 with α = 0.25, what is w after 1 Gradient Descent step? (dJ/dw = 2(w − 4))',
        options: ['w = 5.0', 'w = 4.0', 'w = 7.0', 'w = 5.5'],
        correctIndex: 0,
        explanation: 'grad = 2(6 − 4) = 4. w_new = 6 − 0.25 × 4 = 5.0.',
      },
      {
        id: 'pt-m3',
        kind: 'formula',
        topicTag: 'Information Theory',
        question: 'A tree node contains 3 Positive and 1 Negative sample. What is its Gini Impurity?',
        options: ['0.500', '0.375', '0.250', '0.000'],
        correctIndex: 1,
        explanation: 'p₊ = 3/4 = 0.75, p₋ = 1/4 = 0.25. Gini = 1 − (0.75² + 0.25²) = 1 − (0.5625 + 0.0625) = 0.375.',
      },
      {
        id: 'pt-m4',
        kind: 'numerical',
        topicTag: 'Evaluation Metrics',
        question: 'A binary classifier produces TP = 40, FP = 10, FN = 10, TN = 40. What are Precision and Recall?',
        options: ['Precision = 0.80, Recall = 0.80', 'Precision = 0.90, Recall = 0.50', 'Precision = 0.50, Recall = 0.80', 'Precision = 0.80, Recall = 0.40'],
        correctIndex: 0,
        explanation: 'Precision = TP/(TP+FP) = 40/50 = 0.80. Recall = TP/(TP+FN) = 40/50 = 0.80.',
      },
    ],
  },
  {
    id: 'deck-python-algos',
    title: 'Chapter Test 3: Python, Preprocessing & Algorithm Identification',
    description: 'Python Scikit-learn API checks, scaling rules, and choosing the right algorithm for real scenarios.',
    questions: [
      {
        id: 'pt-p1',
        kind: 'python',
        topicTag: 'Scikit-learn Pipeline',
        question: 'Which code correctly scales Test data without causing Data Leakage?',
        options: [
          'scaler.fit_transform(X_test)',
          'scaler.fit(X_train); X_tr = scaler.transform(X_train); X_te = scaler.transform(X_test)',
          'scaler.fit(X_all); scaler.transform(X_test)',
          'StandardScaler does not have a .transform() method',
        ],
        correctIndex: 1,
        explanation: 'Fit ONLY on X_train, then call .transform() on both X_train and X_test.',
      },
      {
        id: 'pt-p2',
        kind: 'algorithm-id',
        topicTag: 'Algorithm Selection',
        question: 'Your 2D data forms two intertwined crescent moons with 5% noisy outlier points. Which clustering algorithm handles both shapes and outliers?',
        options: ['K-Means (K=2)', 'DBSCAN', 'Simple Linear Regression', 'Apriori'],
        correctIndex: 1,
        explanation: 'DBSCAN traces arbitrary density-connected crescent shapes and labels isolated points as -1 (Noise).',
      },
      {
        id: 'pt-p3',
        kind: 'algorithm-id',
        topicTag: 'Regularization',
        question: 'You have 40 correlated features and want a linear regression model that shrinks irrelevant weights to EXACT zero. Which model do you pick?',
        options: ['OLS LinearRegression', 'Ridge (L2)', 'Lasso (L1)', 'GaussianNB'],
        correctIndex: 2,
        explanation: 'Lasso’s L1 penalty |w| snaps weak feature coefficients to exact 0, acting as embedded feature selection.',
      },
      {
        id: 'pt-p4',
        kind: 'conceptual',
        topicTag: 'Association Rules',
        question: 'Why cannot Apriori / FP-Growth run directly on a house-price regression table?',
        options: [
          'House prices are too small',
          'Association rules require discrete transaction item-baskets rather than continuous regression rows',
          'Apriori is only for images',
          'Apriori needs a target column',
        ],
        correctIndex: 1,
        explanation: 'Apriori mines co-occurring itemsets across market-basket transactions.',
      },
    ],
  },
];

export const GLOSSARY_TERMS: { term: string; category: string; definition: string; formula?: string }[] = [
  { term: 'Overfitting', category: 'Foundations', definition: 'Memorizing training noise so training error is near 0 but test error is high.' },
  { term: 'Underfitting', category: 'Foundations', definition: 'Model is too simple to learn the real pattern, giving high error on both train and test.' },
  { term: 'Data Leakage', category: 'Preprocessing', definition: 'When test or future target information accidentally influences training features or scaling.' },
  { term: 'Bias-Variance Tradeoff', category: 'Foundations', definition: 'Balancing oversimplification error (Bias) against noise sensitivity (Variance).', formula: '\\text{Err} = \\text{Bias}^2 + \\text{Var} + \\sigma^2' },
  { term: 'Gradient Descent', category: 'Optimization', definition: 'Iterative downhill parameter update moving opposite the cost gradient.', formula: 'w \\leftarrow w - \\alpha \\nabla J(w)' },
  { term: 'Gini Impurity', category: 'Trees', definition: 'Probability of misclassifying a random item inside a node (0 = pure).', formula: '1 - \\sum p_k^2' },
  { term: 'Eigenvalue & Eigenvector', category: 'Linear Algebra', definition: 'Direction v that stays unrotated under matrix Σ, scaled by variance λ.', formula: '\\Sigma v = \\lambda v' },
  { term: 'Silhouette Score', category: 'Clustering', definition: 'Measures how close points are to their own cluster vs nearest neighbor cluster (-1 to +1).' },
  { term: 'Support, Confidence & Lift', category: 'Association Rules', definition: 'Metrics measuring frequency, conditional probability, and true lift beyond independence.' },
  { term: 'Bellman Q-Update', category: 'Classical RL', definition: 'Off-policy temporal difference update learning optimal action-values Q(s,a).', formula: 'Q(s,a) \\leftarrow Q + \\alpha(r + \\gamma\\max Q\' - Q)' },
];
