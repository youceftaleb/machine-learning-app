from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score
)
import pandas as pd
import numpy as np

class ModelEvaluator:
    """Evaluate model performance"""
    
    @staticmethod
    def evaluate_classification(y_true, y_pred, average='weighted'):
        """Evaluate classification model"""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
            'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average=average, zero_division=0)
        }
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Classification report
        report = classification_report(y_true, y_pred, zero_division=0, output_dict=True)
        
        return metrics, cm, report
    
    @staticmethod
    def evaluate_regression(y_true, y_pred):
        """Evaluate regression model"""
        metrics = {
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2_score': r2_score(y_true, y_pred)
        }
        
        return metrics
    
    @staticmethod
    def create_metrics_dataframe(metrics):
        """Create a DataFrame from metrics dictionary"""
        return pd.DataFrame([metrics]).T.rename(columns={0: 'Value'})