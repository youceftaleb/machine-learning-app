from sklearn.linear_model import LinearRegression, Ridge, Lasso
from .base_model import BaseModel

class LinearRegressionModel(BaseModel):
    """Linear Regression Model"""
    
    def __init__(self, regularization='none', alpha=1.0):
        super().__init__(name='Linear Regression')
        self.regularization = regularization
        self.alpha = alpha
        
        if regularization == 'none':
            self.model = LinearRegression()
        elif regularization == 'ridge':
            self.model = Ridge(alpha=alpha)
        elif regularization == 'lasso':
            self.model = Lasso(alpha=alpha)
        else:
            raise ValueError(f"Unknown regularization type: {regularization}")
    
    def train(self):
        """Train Linear Regression model"""
        if self.X_train is None or self.y_train is None:
            raise ValueError("Data must be prepared before training")
        
        self.model.fit(self.X_train, self.y_train)
        self.is_trained = True
        
        return self.model
    
    def get_params(self):
        """Get model parameters"""
        params = {
            'regularization': self.regularization
        }
        
        if self.regularization in ['ridge', 'lasso']:
            params['alpha'] = self.alpha
        
        return params
    
    def get_coefficients(self, feature_names):
        """Get model coefficients"""
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        coefficients = self.model.coef_
        intercept = self.model.intercept_
        
        coef_dict = dict(zip(feature_names, coefficients))
        coef_dict['intercept'] = intercept
        
        return coef_dict