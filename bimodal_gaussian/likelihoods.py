import numpy as np
from scipy import stats, special
from local_utils import delaunaytor

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)



class SquareLogLikelihood(delaunaytor.DelaunayLogLikelihood):
    def __init__(self, corners, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.corners = corners
    def __call__(self, population_parameters):
        (tri_parameters, corner_weights) = population_parameters
        corner_weights = corner_weights.squeeze()
        triangulation_parameters = np.vstack([tri_parameters, np.c_[self.corners, corner_weights.T]])
        return super().__call__(triangulation_parameters)
