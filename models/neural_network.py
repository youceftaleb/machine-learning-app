from sklearn.neural_network import MLPClassifier, MLPRegressor
from .base_model import BaseModel

class NeuralNetworkModel(BaseModel):
    """Neural Network Model (Multi-layer Perceptron)"""
    
    def __init__(self, task_type='classification', hidden_layers=(100,), activation='relu', 
                 solver='adam', learning_rate=0.001, max_iter=200, random_state=42):
        super().__init__(name='Neural Network')
        self.task_type = task_type
        self.hidden_layers = hidden_layers
        self.activation = activation
        self.solver = solver
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.random_state = random_state
        
        if task_type == 'classification':
            self.model = MLPClassifier(
                hidden_layer_sizes=hidden_layers,
                activation=activation,
                solver=solver,
                learning_rate_init=learning_rate,
                max_iter=max_iter,
                random_state=random_state,
                early_stopping=True,
                validation_fraction=0.1
            )
        else:
            self.model = MLPRegressor(
                hidden_layer_sizes=hidden_layers,
                activation=activation,
                solver=solver,
                learning_rate_init=learning_rate,
                max_iter=max_iter,
                random_state=random_state,
                early_stopping=True,
                validation_fraction=0.1
            )
    
    def train(self):
        """Train Neural Network model"""
        if self.X_train is None or self.y_train is None:
            raise ValueError("Data must be prepared before training")
        
        self.model.fit(self.X_train, self.y_train)
        self.is_trained = True
        
        return self.model
    
    def get_params(self):
        """Get model parameters"""
        return {
            'task_type': self.task_type,
            'hidden_layers': self.hidden_layers,
            'activation': self.activation,
            'solver': self.solver,
            'learning_rate': self.learning_rate,
            'max_iter': self.max_iter
        }
    
    def get_training_info(self):
        """Get training information"""
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        info = {
            'n_iterations': self.model.n_iter_,
            'n_layers': self.model.n_layers_,
            'n_outputs': self.model.n_outputs_,
        }
        
        if hasattr(self.model, 'loss_curve_'):
            info['loss_curve'] = self.model.loss_curve_
        
        if hasattr(self.model, 'validation_scores_'):
            info['validation_scores'] = self.model.validation_scores_
        
        return info