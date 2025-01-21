# config.py
import numpy as np
import os

empirical_noise = np.load(os.path.join(os.path.dirname(__file__), 'empirical_noise.npy'))[::8, :]

#print(empirical_noise.shape)