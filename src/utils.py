import numpy as np
import pandas as pd

def haversine(lat1, lon1, lat2, lon2):
    """
    Calculate the great circle distance in kilometers between two points 
    on the earth (specified in decimal degrees)
    """
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0)**2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


class SafeLabelEncoder:
    """
    A wrapper around LabelEncoder that handles previously unseen labels gracefully
    by assigning them to an 'Unknown' index or default value.
    """
    def __init__(self, encoder, default_value=0):
        self.encoder = encoder
        self.classes_ = set(encoder.classes_)
        self.default_value = default_value

    def transform_single(self, val):
        if val in self.classes_:
            return int(self.encoder.transform([val])[0])
        return int(self.default_value)

    def transform_series(self, series):
        return series.apply(lambda x: self.transform_single(x))
