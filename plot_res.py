import os
import pickle
import numpy as np
import pandas as pd
from load_save import load,save
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

def bar_plot(label, data1, data2, metric):

    # create data
    df = pd.DataFrame([data1, data2],
                      columns=label)
    df1 = pd.DataFrame()
    df1['Learn Rate(%)'] = [70, 80]
    df = pd.concat((df1, df), axis=1)
    # plot grouped bar chart
    df.plot(x='Learn Rate(%)',
            kind='bar',
            stacked=False)

    plt.ylabel(metric)
    plt.legend(loc='center')

    if not os.path.exists('./Results'):
        os.makedirs('./Results')

    plt.savefig('./Results/' + metric + '.png', dpi=900)
    plt.show(block=False)

def load_and_plot_roc(file_path, output_path):
    # Load AUC, TPR, and FPR values from the pickle file
    with open(file_path, 'rb') as f:
        data = pickle.load(f)

    auc_values = data['auc']
    tpr_values = data['tpr']
    fpr_values = data['fpr']

    # Plotting the ROC curves
    plt.figure(figsize=(10, 8))

    for classifier in auc_values.keys():
        fpr = fpr_values[classifier]
        tpr = tpr_values[classifier]
        plt.plot([0, fpr, 1], [0, tpr, 1], label=f'{classifier} (AUC = {auc_values[classifier]:.2f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc='lower right')
    plt.savefig(output_path, dpi=900)
    plt.show()

    # Print AUC values
    for classifier, auc_value in auc_values.items():
        print(f'{classifier} AUC: {auc_value:.2f}')




def plot_res():
    metrices= load('Metrices')
    methods=['LS-SVM', 'DCNN', ' VGGNet','ResNet','I-RNN']
    metrices_plot=['Accuracy', 'Precision', 'Sensitivity', 'Specificity', 'F-Measure', 'MCC', 'NPV', 'FPR', 'FNR']
# Bar plot
    for i in range(len(metrices_plot)):
        bar_plot(methods, metrices[0][i,:], metrices[1][i,:], metrices_plot[i])

    for i in range(2):
        # Table

        print('Testing Metrices-Learn Rate'+ str(i+1))
        tab=pd.DataFrame(metrices[i], index=metrices_plot, columns=methods)
        print(tab)
        excel_file_path = './Results/table_dataset with Learn Rate' + str(i + 1) + '.xlsx'
        tab.to_excel(excel_file_path, index= metrices_plot)  # Specify index=False to exclude index column

        # Plot ROC curves for 70%
        load_and_plot_roc('Saved data/auc_tpr_fpr_values_70.pkl', 'Results/ROC_Curves_70.png')

        # Plot ROC curves for 80%
        load_and_plot_roc('Saved data/auc_tpr_fpr_values_80.pkl', 'Results/ROC_Curves_80.png')


def confusion_mat():
    # Load confusion matrix
    cm = load('cm1')
    class_names = ['NORMAL', 'GLAUCOMA']



    # Plot confusion matrix
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap=plt.cm.Blues, xticks_rotation=25)

    # Reduce font sizes
    plt.xticks(fontsize=8)
    plt.yticks(fontsize=8)
    plt.xlabel('Predicted Label', fontsize=10)
    plt.ylabel('True Label', fontsize=10)
    plt.title('Confusion Matrix', fontsize=12)

    # Save the confusion matrix plot
    plt.savefig('./Results/confusion_matrix1.png', dpi=900)
    plt.show()

    # Load confusion matrix
    cm = load('cm2')
    # Define class names
    class_names = ['NORMAL', 'GLAUCOMA']
    # Plot confusion matrix

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap=plt.cm.Blues, xticks_rotation=25)

    # Reduce font sizes
    plt.xticks(fontsize=8)
    plt.yticks(fontsize=8)
    plt.xlabel('Predicted Label', fontsize=10)
    plt.ylabel('True Label', fontsize=10)
    plt.title('Confusion Matrix', fontsize=12)

    # Save the confusion matrix plot
    plt.savefig('./Results/confusion_matrix2.png', dpi=900)
    plt.show()

#
# plot_res()
# confusion_mat()