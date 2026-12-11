"""Loss-based stopping counter used by the training loop. Validation-loss stopping and Pearson-based model selection are separate decisions in train.py. The state reference retained here is not a cloned checkpoint.
"""

import torch

class EarlyStopping:
    """Track lower-is-better validation loss and a patience counter; Pearson snapshot selection remains in train.py.
    """
    def __init__(self, patience=10):
        """Implementation notes
        --------------------
        Initialize EarlyStopping, validate the supplied configuration and create its persistent state/layers. Construction does not perform model training or fit data-dependent statistics.
        
        Parameter notes
        ---------------
        patience: Number of consecutive non-improving loss observations tolerated before stopping.
        """
        self.patience = patience
        self.counter = 0
        self.best_loss = float('inf')
        self.best_state = None

    def step(self, loss, model):
        """Implementation notes
        --------------------
        Update the non-improvement counter using a lower-is-better loss and report whether patience is exhausted. The stored state_dict is not deep-copied here; the main trainer independently selects a deep-copied Pearson-best model.
        
        Parameter notes
        ---------------
        loss: Current scalar validation loss; strictly smaller values count as improvements.
        model: PyTorch regression model being trained, evaluated, explained or serialized.
        """
        if loss < self.best_loss:
            self.best_loss = loss
            self.best_state = model.state_dict()
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience

    def restore_best(self, model):
        """Implementation notes
        --------------------
        Load the stored state into the supplied model and return that model. Call only after a state has been recorded; this method does not construct a new model or optimizer.
        
        Parameter notes
        ---------------
        model: PyTorch regression model being trained, evaluated, explained or serialized.
        """
        model.load_state_dict(self.best_state)
        return model
