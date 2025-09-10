from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from scipy.optimize import minimize
import logging

class BayesianOptimizer:
    """Bayesian optimization for architecture search"""
    
    def __init__(self, bounds: Dict[str, Tuple[float, float]]):
        self.bounds = bounds
        self.gp = GaussianProcessRegressor(
            kernel=Matern(length_scale=1.0, nu=2.5),
            alpha=1e-6,
            normalize_y=True,
            n_restarts_optimizer=5
        )
        self.X_observed = []
        self.y_observed = []
        self.logger = logging.getLogger(__name__)
    
    def update(self, architecture_features: np.ndarray, performance: float):
        """Update the GP with new observation"""
        self.X_observed.append(architecture_features)
        self.y_observed.append(performance)
        
        if len(self.X_observed) > 1:
            X = np.array(self.X_observed)
            y = np.array(self.y_observed)
            self.gp.fit(X, y)
    
    def suggest_next(self, n_suggestions: int = 1) -> List[np.ndarray]:
        """Suggest next architecture parameters to evaluate"""
        if len(self.X_observed) < 2:
            # Random suggestions for initial points
            suggestions = []
            for _ in range(n_suggestions):
                suggestion = []
                for param, (low, high) in self.bounds.items():
                    suggestion.append(np.random.uniform(low, high))
                suggestions.append(np.array(suggestion))
            return suggestions
        
        suggestions = []
        for _ in range(n_suggestions):
            result = minimize(
                fun=self._acquisition_function,
                x0=self._get_random_point(),
                bounds=list(self.bounds.values()),
                method='L-BFGS-B'
            )
            suggestions.append(result.x)
        
        return suggestions
    
    def _acquisition_function(self, x: np.ndarray) -> float:
        """Expected Improvement acquisition function"""
        x = x.reshape(1, -1)
        mu, sigma = self.gp.predict(x, return_std=True)
        
        if len(self.y_observed) == 0:
            return 0
        
        best_y = max(self.y_observed)
        improvement = mu - best_y
        
        if sigma == 0:
            return 0
        
        z = improvement / sigma
        ei = improvement * self._normal_cdf(z) + sigma * self._normal_pdf(z)
        
        return -ei[0]  # Minimize negative EI
    
    def _get_random_point(self) -> np.ndarray:
        """Get random point within bounds"""
        point = []
        for param, (low, high) in self.bounds.items():
            point.append(np.random.uniform(low, high))
        return np.array(point)
    
    def _normal_pdf(self, x: float) -> float:
        """Normal probability density function"""
        return np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)
    
    def _normal_cdf(self, x: float) -> float:
        """Normal cumulative distribution function"""
        return 0.5 * (1 + np.sign(x) * np.sqrt(1 - np.exp(-2 * x**2 / np.pi)))