"""Data-independent public prediction lookup for the declared public catalogue.

Weights are also archived; the catalogue freezes their MC-averaged prediction
as a pointwise function before the private query. This service needs no labels,
private row IDs, research CSVs, or GPU. Inputs outside the declared catalogue
raise an error and are outside the current validation.
"""
import numpy as np

class PublicPredictor:
    def __init__(self,path,base='graph_RF'):
        with np.load(path) as z:
            names=list(z['names']);p=z['predictions'][names.index(base)]
            self.values={tuple(row):float(v) for row,v in zip(z['categories'],p)}
    def predict(self,categories):
        return np.array([self.values[tuple(row)] for row in categories])
