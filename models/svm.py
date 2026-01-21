from sklearn.svm import SVC, SVR
from .base_model import BaseModel

class SVMModel(BaseModel):
    """Support Vector Machine Model"""
    
    def __init__(self, task_type='classification', kernel='rbf', C=1.0, gamma='scale', degree=3):
        super().__init__(name='Support Vector Machine')
        self.task_type = task_type
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.degree = degree
        
        if task_type == 'classification':
            self.model = SVC(
                kernel=kernel,
                C=C,
                gamma=gamma,
                degree=degree,
                probability=True  # Enable probability estimates
            )
        else:
            self.model = SVR(
                kernel=kernel,
                C=C,
                gamma=gamma,
                degree=degree
            )
    
    def train(self):
        """Train SVM model"""
        if self.X_train is None or self.y_train is None:
            raise ValueError("Data must be prepared before training")
        
        self.model.fit(self.X_train, self.y_train)
        self.is_trained = True
        
        return self.model
    
    def get_params(self):
        """Get model parameters"""
        return {
            'task_type': self.task_type,
            'kernel': self.kernel,
            'C': self.C,
            'gamma': self.gamma,
            'degree': self.degree
        }
    
    def get_support_vectors_info(self):
        """Get information about support vectors"""
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        return {
            'n_support_vectors': len(self.model.support_vectors_),
            'support_vectors_per_class': self.model.n_support_ if hasattr(self.model, 'n_support_') else None
        }