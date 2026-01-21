from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from .base_model import BaseModel

class KNNModel(BaseModel):
    """K-Nearest Neighbors Model"""
    
    def __init__(self, task_type='classification', n_neighbors=5, weights='uniform', metric='minkowski'):
        super().__init__(name='K-Nearest Neighbors')
        self.task_type = task_type
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric
        
        if task_type == 'classification':
            self.model = KNeighborsClassifier(
                n_neighbors=n_neighbors,
                weights=weights,
                metric=metric
            )
        else:
            self.model = KNeighborsRegressor(
                n_neighbors=n_neighbors,
                weights=weights,
                metric=metric
            )
    
    def train(self):
        """Train KNN model"""
        if self.X_train is None or self.y_train is None:
            raise ValueError("Data must be prepared before training")
        
        self.model.fit(self.X_train, self.y_train)
        self.is_trained = True
        
        return self.model
    
    def get_params(self):
        """Get model parameters"""
        return {
            'n_neighbors': self.n_neighbors,
            'weights': self.weights,
            'metric': self.metric,
            'task_type': self.task_type
        }