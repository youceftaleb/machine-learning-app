from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from .base_model import BaseModel

class NaiveBayesModel(BaseModel):
    """Naive Bayes Model"""
    
    def __init__(self, nb_type='gaussian', alpha=1.0):
        super().__init__(name='Naive Bayes')
        self.nb_type = nb_type
        self.alpha = alpha
        
        if nb_type == 'gaussian':
            self.model = GaussianNB()
        elif nb_type == 'multinomial':
            self.model = MultinomialNB(alpha=alpha)
        elif nb_type == 'bernoulli':
            self.model = BernoulliNB(alpha=alpha)
        else:
            raise ValueError(f"Unknown Naive Bayes type: {nb_type}")
    
    def train(self):
        """Train Naive Bayes model"""
        if self.X_train is None or self.y_train is None:
            raise ValueError("Data must be prepared before training")
        
        self.model.fit(self.X_train, self.y_train)
        self.is_trained = True
        
        return self.model
    
    def get_params(self):
        """Get model parameters"""
        params = {
            'nb_type': self.nb_type
        }
        
        if self.nb_type in ['multinomial', 'bernoulli']:
            params['alpha'] = self.alpha
        
        return params