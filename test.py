import numpy as np
import matplotlib
import matplotlib.pyplot as plt

x = np.linspace(0, 10, int(1e4))


def parabola(X):
    return 5*X**2+3X-2


y = parabola(x)