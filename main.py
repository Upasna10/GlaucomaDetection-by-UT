from HBWPO import *
from objective_fun import obj_fun
from classifer import *
from load_save import load, save
from plot_res import *
from data_gen import *
import numpy as np
def full_analysis():
    datagen()
    X_train = load('X_train')
    X_test = load('X_test')
    y_train = load('y_train')
    y_test = load('y_test')

    for i in range(2):
        save('cur_X_train', X_train[i])
        save('cur_X_test', X_test[i])
        save('cur_y_train', y_train[i])
        save('cur_y_test', y_test[i])
        print(X_train[i].shape)
        print(y_train[i].shape)
        print(X_test[i].shape)
        print(y_test[i].shape)

        # Optimization parameters
        lb = (np.zeros([1, X_train[i].shape[1]]).astype('int16')).tolist()[0]
        ub = (np.ones([1, X_train[i].shape[1]]).astype('int16')).tolist()[0]

        prb_size = len(lb)
        pop_size = 1
        epoch = 1
        problem_dict1 = {
            "fit_func": obj_fun,
            "lb": lb,
            "ub": ub,
            "minmax": "min"
        }

        best_fitness, pro_best_solution = HBWO(obj_fun, lb, ub, prb_size, pop_size,epoch)

        print("Best Fitness:", best_fitness)
        print("Best Solution:", pro_best_solution)

        soln = np.round(pro_best_solution)
        selected_indices = np.where(soln == 1)[0]

        # Converting lists to numpy arrays for advanced indexing
        X_train_np = np.array(X_train[i])
        X_test_np = np.array(X_test[i])
        y_train_np = np.array(y_train[i])
        y_test_np = np.array(y_test[i])

        selected_x_train = X_train_np[:, selected_indices]
        selected_x_test = X_test_np[:, selected_indices]
        selected_y_train = y_train_np
        selected_y_test = y_test_np

        # proposed (Improved Recurrent Neural Network (I-RNN))
        y_pred, cm = IRNN(selected_x_train, selected_y_train, selected_x_test, selected_y_test)
        save('PROPOSED_met', cm)


        #Resnet
        ypre, cm = resnet(X_train[i], y_train[i], X_test[i], y_test[i])
        save('Resnet_met', cm)

        #VGGNET
        y_pred, cm = vgg_net(X_train[i], y_train[i], X_test[i], y_test[i])
        save('Vggnet_met', cm)



        #DCNN
        y_pred, cm =Dcnn(X_train[i], y_train[i], X_test[i], y_test[i])
        save('DCNN_met', cm)


        #SVM
        y_pred, cm = SVM(X_train[i], y_train[i], X_test[i], y_test[i])
        save('SVM_met', cm)





a =1

if a == 1:
    full_analysis()

plot_res()
confusion_mat()
