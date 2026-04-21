# Median Absolute Deviation (MAD) spike detection

## Example 
from scipy.signal import medfilt
import numpy as np

def hampel_filter(x, window=5, n_sigma=3):
    median = medfilt(x, window)
    mad = np.median(np.abs(x - median))
    threshold = n_sigma * 1.4826 * mad
    outliers = np.abs(x - median) > threshold
    x_clean = x.copy()
    x_clean[outliers] = median[outliers]
    return x_clean, outliers

