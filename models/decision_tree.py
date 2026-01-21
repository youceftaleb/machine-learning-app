from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from .base_model import BaseModel

class DecisionTreeModel(BaseModel):
    """Decision Tree Model (C4.5 algorithm)"""
    
    def __init__(self, task_type='classification', criterion='gini', max_depth=None, 
                 min_samples_split=2, min_samples_leaf=1, random_state=42):
        super().__init__(name='Decision Tree (C4.5)')
        self.task_type = task_type
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        
        if task_type == 'classification':
            # For C4.5-like behavior, use entropy
            self.model = DecisionTreeClassifier(
                criterion='entropy' if criterion == 'entropy' else 'gini',
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=random_state
            )
        else:
            self.model = DecisionTreeRegressor(
                criterion='squared_error',
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=random_state
            )
    
    def train(self):
        """Train Decision Tree model"""
        if self.X_train is None or self.y_train is None:
            raise ValueError("Data must be prepared before training")
        
        self.model.fit(self.X_train, self.y_train)
        self.is_trained = True
        
        return self.model
    
    def get_params(self):
        """Get model parameters"""
        return {
            'task_type': self.task_type,
            'criterion': self.criterion,
            'max_depth': self.max_depth,
            'min_samples_split': self.min_samples_split,
            'min_samples_leaf': self.min_samples_leaf
        }
    
    def get_feature_importance(self, feature_names):
        """Get feature importance scores"""
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        importances = self.model.feature_importances_
        
        return dict(zip(feature_names, importances))