import numpy as np
from load_save import *
from classifer import *


def obj_fun(soln):
    X_train = load('cur_X_train')
    X_test = load('cur_X_test')
    y_train = load('cur_y_train')
    y_test = load('cur_y_test')

    #Feature selection
    soln = np.round(soln[1:])
    selected_indices = np.where(soln == 1)[0]
    if len(selected_indices)<70:
        fit = 100
    else:
        selected_indices = selected_indices[selected_indices < X_train.shape[1]]
        x_train = X_train[:, selected_indices]
        x_test = X_test[:, selected_indices]
    pred, met= IRNN(X_train, y_train, X_test, y_test)
    fit = 1 / met[0]

    return fit

