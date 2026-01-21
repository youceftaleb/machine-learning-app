from sklearn.model_selection import train_test_split
import pandas as pd

class BaseModel:
    """Base class for all ML models"""
    
    def __init__(self, name):
        self.name = name
        self.model = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.predictions = None
        self.is_trained = False
    
    def prepare_data(self, df, feature_columns, target_column, test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        X = df[feature_columns]
        y = df[target_column]
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train(self):
        """Train the model - to be implemented by subclasses"""
        raise NotImplementedError("Subclasses must implement train()")
    
    def predict(self, X=None):
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        if X is None:
            X = self.X_test
        
        self.predictions = self.model.predict(X)
        return self.predictions
    
    def get_model_info(self):
        """Return model information"""
        return {
            'name': self.name,
            'is_trained': self.is_trained,
            'train_size': len(self.X_train) if self.X_train is not None else 0,
            'test_size': len(self.X_test) if self.X_test is not None else 0
        }