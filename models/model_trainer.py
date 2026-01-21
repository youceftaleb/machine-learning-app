import streamlit as st
from .knn import KNNModel
from .naive_bayes import NaiveBayesModel
from .decision_tree import DecisionTreeModel
from .linear_regression import LinearRegressionModel
from .svm import SVMModel
from .neural_network import NeuralNetworkModel
from .model_evaluator import ModelEvaluator

class ModelTrainer:
    """Handle model training workflow"""
    
    def __init__(self, df, feature_columns, target_column):
        self.df = df
        self.feature_columns = feature_columns
        self.target_column = target_column
        self.task_type = None
        self.determine_task_type()
    
    def determine_task_type(self):
        """Determine if it's classification or regression"""
        target_data = self.df[self.target_column]
        
        # Check if target is numeric and has many unique values (likely regression)
        if target_data.dtype in ['float64', 'int64']:
            unique_ratio = len(target_data.unique()) / len(target_data)
            
            if unique_ratio > 0.05:  # More than 5% unique values
                self.task_type = 'regression'
            else:
                self.task_type = 'classification'
        else:
            self.task_type = 'classification'
    
    def get_knn_model(self, n_neighbors, weights, metric):
        """Create and return KNN model"""
        model = KNNModel(
            task_type=self.task_type,
            n_neighbors=n_neighbors,
            weights=weights,
            metric=metric
        )
        return model
    
    def get_naive_bayes_model(self, nb_type, alpha):
        """Create and return Naive Bayes model"""
        if self.task_type == 'regression':
            st.warning("Naive Bayes is designed for classification tasks only.")
            return None
        
        model = NaiveBayesModel(nb_type=nb_type, alpha=alpha)
        return model
    
    def get_decision_tree_model(self, criterion, max_depth, min_samples_split, min_samples_leaf):
        """Create and return Decision Tree model"""
        model = DecisionTreeModel(
            task_type=self.task_type,
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf
        )
        return model
    
    def get_linear_regression_model(self, regularization, alpha):
        """Create and return Linear Regression model"""
        if self.task_type == 'classification':
            st.warning("Linear Regression is designed for regression tasks only.")
            return None
        
        model = LinearRegressionModel(regularization=regularization, alpha=alpha)
        return model
    
    def get_svm_model(self, kernel, C, gamma, degree):
        """Create and return SVM model"""
        model = SVMModel(
            task_type=self.task_type,
            kernel=kernel,
            C=C,
            gamma=gamma,
            degree=degree
        )
        return model
    
    def get_neural_network_model(self, hidden_layers, activation, solver, learning_rate, max_iter):
        """Create and return Neural Network model"""
        model = NeuralNetworkModel(
            task_type=self.task_type,
            hidden_layers=hidden_layers,
            activation=activation,
            solver=solver,
            learning_rate=learning_rate,
            max_iter=max_iter
        )
        return model
    
    def train_and_evaluate(self, model, test_size=0.2):
        """Train model and return evaluation results"""
        # Prepare data
        model.prepare_data(self.df, self.feature_columns, self.target_column, test_size=test_size)
        
        # Train
        model.train()
        
        # Predict
        predictions = model.predict()
        
        # Evaluate
        evaluator = ModelEvaluator()
        
        if self.task_type == 'classification':
            metrics, cm, report = evaluator.evaluate_classification(model.y_test, predictions)
            return {
                'model': model,
                'predictions': predictions,
                'metrics': metrics,
                'confusion_matrix': cm,
                'classification_report': report
            }
        else:
            metrics = evaluator.evaluate_regression(model.y_test, predictions)
            return {
                'model': model,
                'predictions': predictions,
                'metrics': metrics
            }