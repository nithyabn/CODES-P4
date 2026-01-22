
 # ---------------import all packages ------------------#

import cv2,os
import warnings,sys,os
if not sys.warnoptions:
    warnings.simplefilter("ignore")
    os.environ["PYTHONWARNINGS"] = "ignore" # Also affect subprocesses
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import logging
logging.getLogger('tensorflow').disabled = True
import warnings
warnings.filterwarnings("ignore")
from warnings import simplefilter
from sklearn.exceptions import ConvergenceWarning
simplefilter("ignore", category=ConvergenceWarning)
rn,val=0,1000
import pandas as pd,numpy as np,math,re,matplotlib.pyplot as plt,pywt
from scipy import stats
from scipy.io import loadmat
from other.root import *
from other.Confusion_matrix import *
from tensorflow.keras.layers import Layer
from tensorflow.keras import layers, models
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import Convolution2D,Conv2D,MaxPooling2D,Conv2D, MaxPool2D, GlobalAveragePooling2D, Dropout
from tensorflow.keras.layers import Activation, Reshape,Flatten,Concatenate, Add, Input, Dense, Layer,SimpleRNN
from tensorflow.keras.models import Model
from proposed_QNN import QNN
import tensorflow


# #####======================FUNCTION ===============
def qnn_(x_train,y_train, x_test,  y_test, db):

     print('\n QNN Model')
     out= QNN.qnn_classify(x_train, y_train, x_test, y_test, db)
     return out[0],out[1],out[2],out[3]

def bp1_(x_train, y_train, x_test, y_test,db):
        from tensorflow.keras.layers import Dense, Conv2D, BatchNormalization, Activation
        import os
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
        import logging
        logging.getLogger('tensorflow').disabled = True
        import warnings
        warnings.filterwarnings("ignore")
        import keras
        from tensorflow.keras.layers import Dense, Conv2D, BatchNormalization, Activation
        from tensorflow.keras.layers import AveragePooling2D, Input, Flatten
        from tensorflow.keras.optimizers import Adam
        from tensorflow.keras.callbacks import ModelCheckpoint, LearningRateScheduler
        from tensorflow.keras.callbacks import ReduceLROnPlateau
        from tensorflow.keras.preprocessing.image import ImageDataGenerator
        from tensorflow.keras.regularizers import l2
        from tensorflow.keras.models import Model
        import random, numpy as np
        import os
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
        import logging
        logging.getLogger('tensorflow').disabled = True
        import warnings
        warnings.filterwarnings("ignore")


        # Setting Training Hyperparameters
        batch_size = 128  # original ResNet paper uses batch_size = 128 for training
        epochs = 2
        data_augmentation = True
        num_classes = len(np.unique(y_train))

        # Data Preprocessing
        subtract_pixel_mean = True
        n = 3

        # Select ResNet Version
        version = 1

        # Computed depth of
        if version == 1:
            depth = n * 6 + 2
        elif version == 2:
            depth = n * 9 + 2

        predict = []
        for i in range(len(y_train)): predict.append(y_train[i])

        # Model name, depth and version
        model_type = 'ResNet % dv % d' % (depth, version)

        xt = len(x_train)
        yt = len(x_test)

        x_train = np.resize(x_train, (xt, 32, 32, 3))
        x_test = np.resize(x_test, (yt, 32, 32, 3))
        # Input image dimensions.
        input_shape = x_train.shape[1:]

        y_train = y_train.astype('int')
        # Normalize data.
        x_train = x_train.astype('float32') / 255
        x_test = x_test.astype('float32') / 255
        y_test = y_test.astype('int')

        # Convert class vectors to binary class matrices.
        y_train = tensorflow.keras.utils.to_categorical(y_train, num_classes)
        # y_test = tensorflow.keras.utils.to_categorical(y_test, num_classes)

        # Setting LR for different number of Epochs
        def lr_schedule(epoch):
            lr = 0.01
            if epoch > 180:
                lr *= 0.5e-3
            elif epoch > 160:
                lr *= 1e-3
            elif epoch > 120:
                lr *= 1e-2
            elif epoch > 80:
                lr *= 1e-1
            return lr

        # Basic ResNet Building Block
        def resnet_layer(inputs,
                         num_filters=16,
                         kernel_size=3,
                         strides=1,
                         activation='relu', batch_normalization=True):
            conv = Conv2D(num_filters,
                          kernel_size=kernel_size,
                          strides=strides,
                          padding='same',
                          kernel_initializer='he_normal',
                          kernel_regularizer=l2(1e-4))

            x = inputs
            if conv:
                x = conv(x)
                if batch_normalization:
                    x = BatchNormalization()(x)
                if activation is not None:
                    x = Activation(activation)(x)
            else:
                if batch_normalization:
                    x = BatchNormalization()(x)
                if activation is not None:
                    x = Activation(activation)(x)
                x = conv(x)
            return x

        #
        def resnet_v1(input_shape, depth, num_classes=num_classes):
            if (depth - 2) % 6 != 0:
                raise ValueError('depth should be 6n + 2 (eg 20, 32, 44 in [a])')
            # Start model definition.
            num_filters = 16
            num_res_blocks = int((depth - 2) / 6)

            inputs = Input(shape=input_shape)
            x = resnet_layer(inputs=inputs)

            # Instantiate the stack of residual units
            for stack in range(3):
                for res_block in range(num_res_blocks):
                    strides = 1
                    if stack > 0 and res_block == 0:  # first layer but not first stack
                        strides = 2  # downsample
                    y = resnet_layer(inputs=x,
                                     num_filters=num_filters,
                                     strides=strides)
                    y = resnet_layer(inputs=y,
                                     num_filters=num_filters,
                                     activation=None)
                    if stack > 0 and res_block == 0:  # first layer but not first stack
                        # linear projection residual shortcut connection to match
                        # changed dims
                        x = resnet_layer(inputs=x,
                                         num_filters=num_filters,
                                         kernel_size=1,
                                         strides=strides,
                                         activation=None,
                                         batch_normalization=False)
                    x = keras.layers.add([x, y])
                    x = Activation('relu')(x)
                num_filters *= 2

            # Add classifier on top.
            # v1 does not use BN after last shortcut connection-ReLU
            x = AveragePooling2D(pool_size=8)(x)
            y = Flatten()(x)
            outputs = Dense(num_classes,
                            activation='softmax',
                            kernel_initializer='he_normal')(y)

            # Instantiate model.
            model = Model(inputs=inputs, outputs=outputs)
            return model


        # ResNet V2 architecture
        def resnet_v2(input_shape, depth, num_classes=num_classes):
            if (depth - 2) % 9 != 0:
                raise ValueError('depth should be 9n + 2 (eg 56 or 110 in [b])')
            # Start model definition.
            num_filters_in = 16
            num_res_blocks = int((depth - 2) / 9)

            inputs = Input(shape=input_shape)
            # v2 performs Conv2D with BN-ReLU on input before splitting into 2 paths
            x = resnet_layer(inputs=inputs,
                             num_filters=num_filters_in,
                             conv_first=True)

            # Instantiate the stack of residual units
            for stage in range(3):
                for res_block in range(num_res_blocks):
                    activation = 'relu'
                    batch_normalization = True
                    strides = 1
                    if stage == 0:
                        num_filters_out = num_filters_in * 4
                        if res_block == 0:  # first layer and first stage
                            activation = None
                            batch_normalization = False
                    else:
                        num_filters_out = num_filters_in * 2
                        if res_block == 0:  # first layer but not first stage
                            strides = 2  # downsample

                    # bottleneck residual unit
                    y = resnet_layer(inputs=x,
                                     num_filters=num_filters_in,
                                     kernel_size=1,
                                     strides=strides,
                                     activation=activation,
                                     batch_normalization=batch_normalization,
                                     conv_first=False)
                    y = resnet_layer(inputs=y,
                                     num_filters=num_filters_in,
                                     conv_first=False)
                    y = resnet_layer(inputs=y,
                                     num_filters=num_filters_out,
                                     kernel_size=1,
                                     conv_first=False)
                    if res_block == 0:
                        # linear projection residual shortcut connection to match
                        # changed dims
                        x = resnet_layer(inputs=x,
                                         num_filters=num_filters_out,
                                         kernel_size=1,
                                         strides=strides,
                                         activation=None,
                                         batch_normalization=False)
                    x = keras.layers.add([x, y])

                num_filters_in = num_filters_out

            # Add classifier on top.
            # v2 has BN-ReLU before Pooling
            x = BatchNormalization()(x)
            x = Activation('relu')(x)
            x = AveragePooling2D(pool_size=8)(x)
            y = Flatten()(x)
            outputs = Dense(num_classes,
                            activation='softmax',
                            kernel_initializer='he_normal')(y)

            # Instantiate model.
            model = Model(inputs=inputs, outputs=outputs)
            return model

        # Main function
        if version == 2:
            model = resnet_v2(input_shape=input_shape, depth=depth)
        else:
            model = resnet_v1(input_shape=input_shape, depth=depth)

        model.compile(loss='categorical_crossentropy',
                      optimizer=Adam(learning_rate=lr_schedule(0)),
                      metrics=['accuracy'])

        # Prepare model model saving directory.
        save_dir = os.path.join(os.getcwd(), 'saved_models')
        model_name = 'cifar10_% s_model.{epoch:03d}.h5' % model_type
        if not os.path.isdir(save_dir):
            os.makedirs(save_dir)
        filepath = os.path.join(save_dir, model_name)

        # Prepare callbacks for model saving and for learning rate adjustment.
        checkpoint = ModelCheckpoint(filepath=filepath,
                                     monitor='val_acc',
                                     verbose=0,
                                     save_best_only=True)

        lr_scheduler = LearningRateScheduler(lr_schedule)

        lr_reducer = ReduceLROnPlateau(factor=np.sqrt(0.1),
                                       cooldown=0,
                                       patience=5,
                                       min_lr=0.5e-6)

        callbacks = [checkpoint, lr_reducer, lr_scheduler]

        # Run training, with or without data augmentation.
        if not data_augmentation:
            model.fit(x_train, y_train,
                      batch_size=batch_size,
                      epochs=epochs,
                      validation_data=(x_test, y_test),
                      shuffle=True,
                      callbacks=callbacks)
        else:
            # This will do preprocessing and realtime data augmentation:
            datagen = ImageDataGenerator(
                # set input mean to 0 over the dataset
                featurewise_center=False,
                # set each sample mean to 0
                samplewise_center=False,
                # divide inputs by std of dataset
                featurewise_std_normalization=False,
                # divide each input by its std
                samplewise_std_normalization=False,
                # apply ZCA whitening
                zca_whitening=False,
                # epsilon for ZCA whitening
                zca_epsilon=1e-06,
                # randomly rotate images in the range (deg 0 to 180)
                rotation_range=0,
                # randomly shift images horizontally
                width_shift_range=0.1,
                # randomly shift images vertically
                height_shift_range=0.1,
                # set range for random shear
                shear_range=0.,
                # set range for random zoom
                zoom_range=0.,
                # set range for random channel shifts
                channel_shift_range=0.,
                # set mode for filling points outside the input boundaries
                fill_mode='nearest',
                # value used for fill_mode = "constant"
                cval=0.,
                # randomly flip images
                horizontal_flip=True,
                # randomly flip images
                vertical_flip=False,
                # set rescaling factor (applied before any other transformation)
                rescale=None,
                # set function that will be applied on each input
                preprocessing_function=None,
                # image data format, either "channels_first" or "channels_last"
                data_format=None,
                # fraction of images reserved for validation (strictly between 0 and 1)
                validation_split=0.0)

            # Compute quantities required for featurewise normalization
            # (std, mean, and principal components if ZCA whitening is applied).
            datagen.fit(x_train)

        # Prediction.
        pred = model.predict(x_test)
        y_pred = array(pred, axis=[2, db])
        out, cm = multi_confu_matrix(y_test, y_pred, l, m)
        return out, y_pred, cm[0], cm[1]

def bp2_(x_train,  y_train,x_test, y_test, db):
        # RBM #
        from sklearn.neural_network import BernoulliRBM
        from sklearn.pipeline import Pipeline
        from sklearn.linear_model import LogisticRegression
        from sklearn.datasets import fetch_openml
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import MinMaxScaler


        # Preprocessing: Scale features to [0, 1] range
        scaler = MinMaxScaler()
        X_train = scaler.fit_transform(x_train)
        X_test = scaler.transform(x_test)

        # Define RBM model
        rbm = BernoulliRBM(n_components=256, learning_rate=0.1, n_iter=10, verbose=True, random_state=42)

        # Define logistic regression classifier
        logistic = LogisticRegression(max_iter=100, solver='lbfgs', multi_class='auto')

        # Create a pipeline combining RBM and logistic regression
        classifier = Pipeline(steps=[('rbm', rbm), ('logistic', logistic)])

        # Training the RBM-Logistic pipeline
        classifier.fit(X_train, y_train)

        # Evaluation
        y_pred = classifier.predict(X_test)
        # print(classification_report(y_test, y_pred))
        y_pred = array(y_pred, axis=[2, db])
        out, cm = multi_confu_matrix(y_test, y_pred, ll, mm)
        return out, y_pred, cm[0], cm[1]


def statistical_f(X):
     kurtosis_feat = np.mean(stats.kurtosis(X, fisher=False))
     skewness_feat = np.mean(stats.skew(X))
     mean_feat = np.mean(X)
     median_feat = np.median(X)
     std_feat = np.std(X)
     var_feat = np.var(X)
     return [kurtosis_feat, skewness_feat, mean_feat, median_feat, std_feat, var_feat]


def shannon_entropy(A, mode="auto", verbose=False):
     """
     https://stackoverflow.com/questions/42683287/python-numpy-shannon-entropy-array
     """
     A = np.asarray(A)

     # Determine distribution type
     if mode == "auto":
         condition = np.all(A.astype(float) == A.astype(int))
         if condition:
             mode = "discrete"
         else:
             mode = "continuous"
     if verbose:
         print(mode, file=sys.stderr)
     # Compute shannon entropy
     pA = A / A.sum()
     # Remove zeros
     pA = pA[np.nonzero(pA)[0]]
     return -np.sum(pA * np.log2(pA))




def mutual_information(x, y, mode="auto", normalized=False):
     """
     I(X, Y) = H(X) + H(Y) - H(X,Y)
     https://stackoverflow.com/questions/20491028/optimal-way-to-compute-pairwise-mutual-information-using-numpy
     """
     x = np.asarray(x)
     y = np.asarray(y)
     # Determine distribution type
     if mode == "auto":
         condition_1 = np.all(x.astype(float) == x.astype(int))
         condition_2 = np.all(y.astype(float) == y.astype(int))
         if all([condition_1, condition_2]):
             mode = "discrete"
         else:
             mode = "continuous"

     H_x = shannon_entropy(x, mode=mode)
     H_y = shannon_entropy(y, mode=mode)
     H_xy = shannon_entropy(np.concatenate([x, y]), mode=mode)

     # Mutual Information
     I_xy = H_x + H_y - H_xy
     if normalized:
         return I_xy / np.sqrt(H_x * H_y)
     else:
         return I_xy

def entropy(xx):
    value, counts = np.unique(xx, return_counts=True)
    pi = counts / counts.sum()
    ent = np.sum(-pi * np.log(pi), axis=0)  # entropy
    return ent

def improved_entropy(xx):
    value, counts = np.unique(xx, return_counts=True)
    pi = counts / counts.sum()
    n=len(xx)
    k=1/np.log(n)
    alpha= 1- np.sum(-pi * np.log(pi), axis=0)
    epsilon=np.random.uniform(0,0.125)
    lamta = (alpha**2 + epsilon**2)/2*epsilon
    ent = k * lamta* np.sum(-pi * np.log(pi), axis=0)  # entropy
    return ent
########## read kdd cup big database #########
def inputdata_read_feat_extract():
    if rn is True:
        # reading big data
        dataset = pd.read_excel('Dataset KDD Cup 1999//dataset_corrected.xlsx')
        print('dataset size',dataset.shape)


        # array(['normal.', 'snmpgetattack.', 'named.', 'xlock.', 'smurf.','ipsweep.', 'multihop.', 'xsnoop.', 'sendmail.', 'guess_passwd.', 'saint.', 'buffer_overflow.', 'portsweep.', 'pod.', 'apache2.',
         #        'phf.', 'udpstorm.', 'warezmaster.', 'perl.', 'satan.', 'xterm.',     'mscan.', 'processtable.', 'ps.', 'nmap.', 'rootkit.', 'neptune.',   'loadmodule.', 'imap.', 'back.', 'httptunnel.', 'worm.','mailbomb.', 'ftp_write.', 'teardrop.', 'land.', 'sqlattack.',     'snmpguess.'], dtype=object)
        database = dataset
        f_data=database.copy()
        f_data.iloc[:,1]= f_data.iloc[:,1].factorize()[0]
        f_data.iloc[:,2]= f_data.iloc[:,2].factorize()[0]
        f_data.iloc[:,3]= f_data.iloc[:,3].factorize()[0]
        f_data.iloc[:,-1]= f_data.iloc[:,-1].factorize()[0]
        database=f_data

        unq_tar = np.unique(f_data.iloc[:,-1])
        tmp_data, tmp_tar = [], []
        kt=0
        for tt in range(len(unq_tar)):
             file1 = database[database.iloc[:, -1] == tt][:val].values
             if len(file1)==val:
                 tmp_data.append(file1)
                 tmp_tar.append(np.ones(len(file1)) * kt)
                 kt+=1
        tot_feat = np.concatenate((tmp_data[0], tmp_data[1], tmp_data[2], tmp_data[3],tmp_data[4],tmp_data[5]))
        tot_lab = np.concatenate((tmp_tar[0], tmp_tar[1], tmp_tar[2], tmp_tar[3], tmp_tar[4], tmp_tar[5]))

        np.save('saved data/data',tot_feat)
        np.save('saved data/lab',tot_lab)
    data = np.load('saved data/data.npy')
    Label = np.load('saved data/lab.npy')

    # <<<<<<<<<<<<<< STEP1: PRE-PROCESSING >>>>>>>>>>>>>>#
    def min_max_normalization(data):
        """
        Perform min-max normalization on the input data

        Parameters:
            data (numpy.ndarray): Input data

        Returns:
            numpy.ndarray: Normalized data
        """
        # Calculate min and max values of the data
        min_val = np.min(data)
        max_val = np.max(data)
        # Perform min-max normalization
        normalized_data = (data - min_val) / (max_val - min_val)
        return normalized_data

    nor_feat = min_max_normalization(data)

    def improved_normalization(data):
        """
        Perform min-max normalization on the input data

        Parameters:
            data (numpy.ndarray): Input data

        Returns:
            numpy.ndarray: Normalized data
        """
        # Calculate min and max values of the data
        # Calculate the Euclidean distance (magnitude) of the vector
        euclidean_distance = np.linalg.norm(data)
        min_val = np.min(data)
        max_val = np.max(data)
        # Perform min-max normalization

        xbar = statistics.harmonic_mean(data.flatten())
        normalized_data = (((data - xbar) / (max_val - min_val)) + (data / euclidean_distance)) * (1 / 2)

        return normalized_data

    prop_nor_feat = improved_normalization(data)
    # <<<<<<<<<<<<<< STEP2: BIG DATA HANDLING >>>>>>>>>>>>>>#

    ###MAPPER: partitioned the data ###(D1,D2,D3...)

    preprocessed_data = prop_nor_feat
    # reducer_mf = []
    reducer_f_fun_c = []
    reducer_f_fun_p = []
    reducer_tar = []
    ms = 5
    f = int((len(preprocessed_data) + (ms - (len(preprocessed_data) % ms))) / ms)
    l = int(f - (ms - (len(preprocessed_data) % ms)))

    for i in range(ms):  ##  loop runs upto mapper size
        # splitting data
        if i < ms - 1:
            data,tar = [],[]
            a = i * f
            for j in range(a, f + a):
                data.append(preprocessed_data[j])  ### partitioned the data ###
                tar.append(Label[j])
            ### file in mapper ###EDi
            print(' Data in Mapper processed ')

            enc_data_p = []
            f_fun_h = []
            enc_data_c = []
            # for k in range(len(data)):
            temp_tar = []
            temp_h = []
            temp_en = []
            # for j in range(len(data[k])):
                ### mapper phase###
            ########### feature extraction ########
            F=np.array(data)
            stat_feat, i_entropy,c_entropy = [],[],[]
            for i in range(len(F)):
                F1_c=entropy(F[i])
                c_entropy.append(F1_c)
                # ------------improved entropy feature ------#

                F1=improved_entropy(F[i])
                i_entropy.append(F1)

                # ------------statistical feature ------#
                F2 = statistical_f(F[i])
                stat_feat.append(F2)
            # ------------mutual infomation feature ------#

            dd = np.zeros(F.shape[1])
            # pmi=np.zeros(F.shape[1])
            for i in range(0, F.shape[1]):
                print(np.sum(F[:, i]))
                dd[i] = mutual_information(F[:, i], Label)
            idx = np.argmax(dd)
            minfo_feat = F[:, idx]
            fin_feat_c = np.column_stack((F, np.array(stat_feat), minfo_feat,c_entropy))
            fin_feat_p = np.column_stack((F, np.array(stat_feat), minfo_feat,i_entropy))
            enc_data_p.append(fin_feat_p)
            # f_fun_h.append(temp_h)
            enc_data_c.append(fin_feat_c)
            temp_tar.append(tar)

        reducer_f_fun_p.append(enc_data_p)
        reducer_f_fun_c.append(enc_data_c)
        reducer_tar.append(temp_tar)

    ########### REDUCER : Merge all the data  ###########
    #  Merge the data into a single file #
    merge_reducer_p = []
    merge_reducer_c = []
    merge_reducer_tar=[]
    for mm in range(len(reducer_f_fun_p)):
        merge_reducer_p.extend(reducer_f_fun_p[mm])
        merge_reducer_c.extend(reducer_f_fun_c[mm])
        merge_reducer_tar.extend(reducer_tar[mm])

    reducer_merged_p = np.concatenate((merge_reducer_p))
    reducer_merged_c = np.concatenate((merge_reducer_c))
    reducer_merged_lab = np.concatenate((merge_reducer_tar))
    if rn==1:
        np.save('saved data/fin_feat',reducer_merged_p)
        np.save('saved data/fin_feat_c',reducer_merged_c)
        np.save('saved data/fin_lab',reducer_merged_lab)

    return reducer_merged_p,reducer_merged_c,reducer_merged_lab




def load_data_feat():
    xx=np.load('saved data/fin_feat.npy')
    xx_c=np.load('saved data/fin_feat_c.npy')
    yy=np.load('saved data/fin_lab.npy')
    return xx,yy


class FireModule(object):
    """
    Fire Module computed as per the SqueezeNet paper
    """

    def __init__(self, layer_number: int, activation: str, kernel_initializer: str) -> None:
        """
        Constructor

        Arguments:
          layer_number       : Index of the Fire Module
          activation         : Activation to be used
          kernel_initializer : Kernel Weight Initialization technique

        Returns:
          None
        """

        self.layer_number = layer_number
        self.activation = activation
        self.kernel_initializer = kernel_initializer

    def build_module(self, fire_input: Layer) -> Layer:
        """
        Build the SqueezeNet

        Arguments:
          fire_input       : Input to Fire Module

        Returns:
          model            : SqueezeNet
        """

        global one, three, five

        output_size = 128 * (1 + (self.layer_number // 2))

        squeeze_1x1_filters = 16 * (1 + (self.layer_number // 2))
        expand_1x1_filters = expand_3x3_filters = output_size // 2

        squeeze_1x1 = Conv2D(name=f'fire_{self.layer_number + 2}_squeeze_1x1',
                             filters=squeeze_1x1_filters, kernel_size=one, strides=1, padding='valid',
                             activation=self.activation,
                             kernel_initializer=self.kernel_initializer)(fire_input)
        expand_1x1 = Conv2D(name=f'fire_{self.layer_number + 2}_expand_1x1',
                            filters=expand_1x1_filters, kernel_size=one, strides=1, padding='valid',
                            activation=self.activation,
                            kernel_initializer=self.kernel_initializer)(squeeze_1x1)
        expand_3x3 = Conv2D(name=f'fire_{self.layer_number + 2}_expand_3x3',
                            filters=expand_3x3_filters, kernel_size=three, strides=1, padding='same',
                            activation=self.activation,
                            kernel_initializer=self.kernel_initializer)(squeeze_1x1)

        fire = Concatenate(name=f'fire_{self.layer_number + 2}')([expand_1x1, expand_3x3])

        return fire
one = (1, 1)
two = (2, 2)
three = (3, 3)
five = (5, 5)
seven = (7, 7)
thirteen = (13, 13)
compression= 0.1

class SqueezeNet(object):
    """
    SqueezeNet Architecture
    """

    def __init__(self, activation: str = 'relu', kernel_initializer: str = 'glorot_uniform') -> None:
        """
        Constructor

        Arguments:
          activation         : Activation to be used
          kernel_initializer : Kernel Weight Initialization technique

        Returns:
          None
        """

        self.activation = activation
        self.kernel_initializer = kernel_initializer

    def vanilla_model(self, input_shape: tuple = (32, 32, 3), n_classes: int = 2) -> None:
        """
        Vanilla Implementation of SqueezeNet

        Arguments:
          input_shape         : Input Shape of the images
          n_classes           : Number of output classes

        Returns:
          None
        """
        from tensorflow.keras.layers import Input
        inp = Input(shape=input_shape, name='Input')

        # Conv1 Layer
        conv_1 = Conv2D(name="Conv_1",
                        filters=96, kernel_size=seven, strides=2, padding='same', activation=self.activation,
                        kernel_initializer=self.kernel_initializer)(inp)
        maxpool_1 = MaxPool2D(name="MaxPool_1",
                              pool_size=three, strides=2)(conv_1)

        # Fire 2-4
        fire_2 = FireModule(layer_number=0, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(maxpool_1)
        fire_3 = FireModule(layer_number=1, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(fire_2)
        fire_4 = FireModule(layer_number=2, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(fire_3)

        # Max Pool after Fire4 Module
        maxpool_2 = MaxPool2D(name="MaxPool_2",
                              pool_size=three, strides=2)(fire_4)

        # Fire 5-8
        fire_5 = FireModule(layer_number=3, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(maxpool_2)
        fire_6 = FireModule(layer_number=4, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(fire_5)
        fire_7 = FireModule(layer_number=5, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(fire_6)
        fire_8 = FireModule(layer_number=6, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(fire_7)

        # Max Pool after Fire8 Module
        maxpool_3 = MaxPool2D(name="MaxPool_3",
                              pool_size=three, strides=2)(fire_8)

        fire_9 = FireModule(layer_number=7, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(maxpool_3)

        # Dropout
        dropout = Dropout(0.5, name="Dropout")(fire_9)

        # Conv10 layer
        conv_10 = Conv2D(name="Conv_10",
                         filters=1000, kernel_size=one, strides=1, padding='valid', activation=self.activation,
                         kernel_initializer=self.kernel_initializer)(dropout)
        gap_11 = GlobalAveragePooling2D()(conv_10)

        # Add Dense(n_classes) and ouput == Dense layer
        out = Dense(n_classes, activation='softmax')(gap_11)

        self.model = Model(inputs=inp, outputs=out)

    def bypass_model(self, input_shape: tuple = (32, 32, 3), n_classes: int = 2) -> None:
        """
        Residual Inspired Bypass Implementation of SqueezeNet

        Arguments:
          input_shape         : Input Shape of the images
          n_classes           : Number of output classes

        Returns:
          None
        """

        inp = Input(shape=input_shape, name='Input')

        # Conv1 Layer
        conv_1 = Conv2D(name="Conv_1",
                        filters=96, kernel_size=seven, strides=2, padding='same', activation=self.activation,
                        kernel_initializer=self.kernel_initializer)(inp)
        maxpool_1 = MaxPool2D(name="MaxPool_1",
                              pool_size=three, strides=2)(conv_1)

        # Fire 2-4
        fire_2 = FireModule(layer_number=0, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(maxpool_1)
        fire_3 = FireModule(layer_number=1, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(fire_2)
        bypass_1 = Add(name="Bypass_1")([fire_2, fire_3])
        fire_4 = FireModule(layer_number=2, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(bypass_1)

        # Max Pool after Fire4 Module
        maxpool_2 = MaxPool2D(name="MaxPool_2",
                              pool_size=three, strides=2)(fire_4)

        # Fire 5-8
        fire_5 = FireModule(layer_number=3, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(maxpool_2)
        bypass_2 = Add(name="Bypass_2")([maxpool_2, fire_5])
        fire_6 = FireModule(layer_number=4, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(bypass_2)
        fire_7 = FireModule(layer_number=5, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(fire_6)
        bypass_3 = Add(name="Bypass_3")([fire_6, fire_7])
        fire_8 = FireModule(layer_number=6, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(bypass_3)

        # Max Pool after Fire8 Module
        maxpool_3 = MaxPool2D(name="MaxPool_3",
                              pool_size=three, strides=2)(fire_8)

        fire_9 = FireModule(layer_number=7, activation=self.activation,
                            kernel_initializer=self.kernel_initializer).build_module(maxpool_3)
        bypass_4 = Add(name="Bypass_4")([maxpool_3, fire_9])

        # Dropout
        dropout = Dropout(0.5, name="Dropout")(bypass_4)

        # Conv10 layer
        conv_10 = Conv2D(name="Conv_10",
                         filters=1000, kernel_size=one, strides=1, padding='valid', activation=self.activation,
                         kernel_initializer=self.kernel_initializer)(dropout)
        gap_11 = GlobalAveragePooling2D()(conv_10)

        out = Dense(4, activation='softmax')(gap_11)

        self.model = Model(inputs=inp, outputs=out)

    def build_model(self, input_shape: tuple = (32, 32, 3), n_classes: int = 4, choice: str = 'vanilla') -> Model:
        """
        Build SqueezeNet

        Arguments:
          input_shape         : Input Shape of the images
          n_classes           : Number of output classes
          choice              : Type of architecture (vanilla/bypass)
        Returns:
          model               : SqueezeNet Model
        """

        if choice == "vanilla":
            self.vanilla_model(input_shape, n_classes)
        else:
            self.bypass_model(input_shape, n_classes)

        return self.model

def squeezenet_(X_train, Y_train, X_test, Y_test, db):
     tr_data, tr_lab, tst_data, tst_lab = X_train, Y_train, X_test, Y_test
     # target = np.concatenate((tr_lab, tst_lab), axis=0)
     ln = len(set(Y_train.flatten()))
     xx = 500
     snet = SqueezeNet()
     model = snet.build_model(n_classes=ln, choice='vanilla')
     model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

     # model.summary()
     tr_lab_init = tr_lab
     tr_lab = tf.keras.utils.to_categorical(tr_lab)
     tr_data = np.resize(tr_data, (xx, 32, 32, 3))
     tr_lab = np.resize(tr_lab, (xx, ln))
     from tensorflow.keras.models import load_model
     if rn == 1: model.fit(tr_data, tr_lab, batch_size=64, epochs=ep,
                           verbose=0)  # model.save('saved data/squeezenet_model.h5')
     model = load_model('saved data/squeezenet_model.h5')
     # plot_model(model, to_file='model_squeezenet.jpg', show_shapes=True, dpi=800)
     tst_data = np.resize(tst_data, (X_test.shape[0], 32, 32, 3))
     y_pred = model.predict(tst_data)
     y_pred = y_pred.argmax(axis=-1)
     # y_pred = np.resize(y_pred, (tr_lab_init.shape))
     y_pred = array(y_pred, axis=[0, db])
     out, cm = multi_confu_matrix(Y_test, y_pred, l, m)
     return out, y_pred, cm[0], cm[1]


def dcnn_(X_train, Y_train, X_test, Y_test, db):
     ln = len(set(Y_train.flatten()))
     cnn_X_train = X_train.reshape((X_train.shape[0], 1, 1, X_train.shape[1]))
     cnn_X_test = X_test.reshape((X_test.shape[0], 1, 1, X_test.shape[1]))

     model = Sequential()
     model.add(Conv2D(16, (1, 1), padding='valid', input_shape=cnn_X_train[0].shape, activation='relu'))
     model.add(MaxPooling2D(pool_size=(1, 1)))

     model.add(Conv2D(32, (1, 1), padding='valid', activation='relu'))
     model.add(MaxPooling2D(pool_size=(1, 1)))
     model.add(Dropout(0.2))

     model.add(Conv2D(64, (1, 1), padding='valid', activation='relu'))
     model.add(MaxPooling2D(pool_size=(1, 1)))
     model.add(Dropout(0.2))

     model.add(Flatten())
     model.add(Dense(64, activation='sigmoid'))
     model.add(Dense(ln, activation='sigmoid'))

     model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
     model.fit(cnn_X_train, Y_train, epochs=ep, batch_size=100, verbose=0)
     print(model)
     pred = model.predict(cnn_X_test)
     y_pred = array(model.predict(cnn_X_test).argmax(axis=-1), axis=[0, db])
     out, cm = multi_confu_matrix(Y_test, y_pred, l, m)
     return out, y_pred, cm[0], cm[1]


def gru_(X_train, Y_train, X_test, Y_test,db):
    # fix random seed for reproducibility
    # load the dataset but only keep the top n words, zero the rest
    ln = len(set(Y_train.flatten()))
    top_words = 5000
    train_X = X_train.reshape(-1, X_train.shape[1], 1)
    test_X = X_test.reshape(-1, X_train.shape[1], 1)
    train_X = train_X.astype('float32')
    test_X = test_X.astype('float32')
    train_X = train_X / train_X.max()
    test_X = test_X / train_X.max()
    # Change the labels from categorical to one-hot encoding
    train_Y = to_categorical(Y_train)
    test_Y = to_categorical(Y_test)
    # Final evaluation of the model
    model = Sequential()
    model.add(GRU(128, input_shape=(train_X.shape[1], train_X.shape[2])))
    model.add(Dropout(0.2))
    # number of features on the output
    model.add(Dense(ln, activation='softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.summary()
    rnn_train = model.fit(train_X, train_Y, batch_size=128, epochs=ep, verbose=0)
    pred = model.predict(test_X)
    y_predict = array(np.argmax(model.predict(test_X), axis=1),axis=[2,db])
    out, cm = multi_confu_matrix(Y_test, y_predict, l, m)
    return out, y_predict, cm[0], cm[1]



def full_analysis_execution(db):
    def reshape_(data):
        # Convert the data to the appropriate data type (e.g., uint8)
        data_uint8 = (data * 255).astype(np.uint8)
        # Reshape and resize the data
        resized_data = np.zeros((len(data), 32, 32, 1), dtype=np.uint8)
        for i in range(len(data_uint8)):
            img = data_uint8[i].reshape(1, data_uint8.shape[1])  # Reshape each feature for processing
            img_resized = cv2.resize(img, (32, 32))  # Resize the feature to the desired shape
            img_resized_3d = np.repeat(img_resized[:, :, np.newaxis], 1, axis=2)  # Convert to 3 channels
            resized_data[i] = img_resized_3d  # Assign the resized image to the corresponding index in the new array
        return resized_data

    # preprocess and feature extraction for data #
    if rn==1: inputdata_read_feat_extract()

    Feat,Target= load_data_feat()

    # <<<<<<<<<<<<<< STEP3: Classification >>>>>>>>>>>>>>#

    def linknet_(x_train, y_train, x_test, y_test, db):

        def encoder_block(inputs, num_filters, name):
            x = layers.Conv2D(num_filters, (3, 3), padding='same', name=f'{name}_conv1')(inputs)
            x = layers.BatchNormalization(name=f'{name}_bn1')(x)
            x = layers.ReLU(name=f'{name}_relu1')(x)
            x = layers.Conv2D(num_filters, (3, 3), padding='same', name=f'{name}_conv2')(x)
            x = layers.BatchNormalization(name=f'{name}_bn2')(x)
            shortcut = x
            x = layers.ReLU(name=f'{name}_relu2')(x)
            x = layers.MaxPooling2D((2, 2))(x)
            return x

        def LinkNetClassification(num_classes, input_shape=(128, 128, 3)):
            inputs = tf.keras.Input(shape=input_shape)
            encoder1 = encoder_block(inputs, 32, 'enc1')
            encoder2 = encoder_block(encoder1, 64, 'enc2')
            encoder3 = encoder_block(encoder2, 128, 'enc3')
            encoder4 = encoder_block(encoder3, 256, 'enc4')

            # Global Average Pooling
            x = layers.GlobalAveragePooling2D()(encoder4)

            # Classification output layer
            outputs = layers.Dense(num_classes, activation='softmax')(x)

            return models.Model(inputs, outputs, name='linknet_classification')

        # print("linknet")
        x_train = reshape_(x_train)
        x_test = reshape_(x_test)
        # Instantiate the LinkNet-like classification model
        ln = len(set(y_train.flatten()))
        num_classes = ln  # Define the number of classes for your classification task
        input_shape = (32, 32, 1)
        model = LinkNetClassification(num_classes, input_shape)
        # Compile the model with appropriate loss and metrics
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        y_train = tf.keras.utils.to_categorical(y_train, num_classes)
        # Train the model
        model.fit(x_train, y_train, batch_size=64, epochs=ep, verbose=0)
        y_predict = model.predict(x_test)
        # y_predict = np.argmax(y_predict, axis=1)
        y_pred = array(np.argmax(y_predict, axis=1), axis=[0, db])
        out, cm = multi_confu_matrix(y_test, y_pred, ll, mm)
        return out, y_pred, cm[0], cm[1]

    def prop_lb(x_train, x_test, y_train, y_test, db):
        print('\nLinknet Model')
        y_predict1 = linknet_(x_train, y_train, x_test, y_test, db)
        print('\nimproved QNN Model')
        y_predict2 = QNN.prop_qnn_classify(x_train, y_train, x_test, y_test, db)
        y_predict = array(np.round(np.mean((y_predict1[1], y_predict2[1]), axis=0)), axis=[1, db])
        return y_predict


    def Testing_process(feat, label, db):
        def comp(X_train, X_test, Y_train, Y_test, db):
            pred = [qnn_, linknet_, gru_, dcnn_, squeezenet_, bp1_, bp2_]
            pos = len(pred)
            lp = np.load('pre_evaluated/tp.npy')
            pred_out = []
            for i in range(0, pos):
                print('lp=' + str(lp) + '_method=' + str(i))
                out, y_pred, cm, ttn = pred[i](X_train, Y_train, X_test, Y_test, db)
                pred_out.append(y_pred)
            return pred_out

        def metrices_(pred, Y_test):
            out = multi_confu_matrix(Y_test, pred)
            return out

        def method(X_train, X_test, Y_train, Y_test):
            vv = []
            vv.extend(comp(X_train, X_test, Y_train, Y_test, db))
            vv.append(prop_lb(X_train, X_test, Y_train, Y_test, db))
            return vv

        learn_percent, learning_percentage = [0.6, 0.7, 0.8, 0.9], ['60', '70', '80', '90']
        for lp, lpstr in zip(learn_percent, learning_percentage):
            feat = feat / np.max(feat)
            X_train, X_test, Y_train, Y_test = train_test_split(feat, label, train_size=lp, random_state=0)
            np.save(f'pre_evaluated/Actual-' + str(lpstr) + str(db), Y_test)
            np.save('pre_evaluated/Y_test', Y_test)
            np.save('pre_evaluated/tp', lp)
            pred_va = np.array(method(X_train, X_test, Y_train, Y_test))
            np.save('pre_evaluated/Predicted-' + str(lpstr) + str(db), pred_va)
            out = np.array([metrices_(pre, Y_test) for idx, pre in enumerate(pred_va)])
            result_ = np.array([out[i][0] for i in range(len(out))])
            TPTN = np.array([out[i][1][0] for i in range(len(out))])
            CM = np.array([out[i][1][1] for i in range(len(out))])
            # qnn_, linknet_, gru_, dcnn_, squeezenet_, bp1_, bp2_
            clmn = ['QNN', 'Linknet', 'GRU', 'DCNN', 'SqueezeNet', 'BASE1', 'BASE2', 'PROPOSED']
            indx = ['accuracy', 'sensitivity', 'specificity', 'precision', 'f_measure', 'mcc', 'npv', 'fpr', 'fnr']
            globals()['df' + lpstr] = pd.DataFrame(result_.transpose(), columns=clmn, index=indx)
            indx1 = ['TP', 'TN', 'FP', 'FN']
            globals()['df_' + lpstr] = pd.DataFrame(TPTN.transpose(), columns=clmn, index=indx1)
            np.save('pre_evaluated/cm-' + str(lpstr) + str(db), CM)
        key = ['60', '70', '80', '90']
        frames = [df_60, df_70, df_80, df_90]
        df1 = pd.concat(frames, keys=key, axis=0)
        df1.to_csv(f'pre_evaluated/TP_TN-' + str(db) + '.csv')
        key = ['60', '70', '80', '90']
        frames = [df60, df70, df80, df90]
        df1 = pd.concat(frames, keys=key, axis=0)
        df1.to_csv(f'pre_evaluated/Performance-' + str(db) + '.csv')

    Testing_process(Feat, Target, db)

    def prop_lb_slf(x_train, x_test, y_train, y_test, db):
        print('\nLinknet Model')
        y_predict1 = linknet_(x_train, y_train, x_test, y_test, db)
        print('\n QNN Model')
        y_predict2 = QNN.qnn_classify(x_train, y_train, x_test, y_test, db)
        y_predict = array(np.round(np.mean((y_predict1[1], y_predict2[1]), axis=0)), axis=[1, db])
        return y_predict

    # ablation analysis #
    def ab_comp(db):
        feat = np.load('saved data/fin_feat' + '.npy')
        feat_o = np.load('saved data/fin_feat_c' + '.npy')
        lab = np.load('saved data/fin_lab.npy')
        f, f_ = [feat, feat_o], 'c'
        label1 = [lab, lab]
        lp1 = [0.7]
        met1, lab1, cm1 = [], [], []
        for lp in lp1:
            c1 = []
            for i in range(0, len(label1)):
                print('LP >>>>>', lp, i)
                fet = f[i]
                fet[np.where(np.isnan(fet))] = 0.1
                fet1 = fet / np.max(fet)
                X_train, X_test, Y_train, Y_test = train_test_split(fet1, label1[i][:len(fet1)], test_size=0.33, random_state=0)
                Y_train[-1], Y_test[-1] = 1, 1
                np.save('pre_evaluated/Y_test.npy', Y_test), np.save('pre_evaluated/tp.npy', lp)
                vv = prop_lb(X_train, X_test, Y_train, Y_test, db)
                c1.append(multi_confu_matrix(Y_test, vv))
            vv = prop_lb_slf(X_train, X_test, Y_train, Y_test, db)
            c1.append(multi_confu_matrix(Y_test, vv))
            comp = np.array(c1)
            vall, clasify_roc, cmm = [], [], []
            for jj in range(len(comp)):
                vall.append(np.array(comp[jj][0]) * hr())
                cmm.append(comp[jj][1])
            class_val, roc_comp = [], []
            for kk in range(len(vall)):
                class_val.append(vall[kk])
            class_val = np.array(class_val)
            met1.append(vall)
            lab1.append(class_val)
            cm1.append(cmm)
        out_com = np.array(met1)[0, :, :]
        clmn = ['conventional normalization', 'conventional entropy', 'conventional hybirdclassifier']
        indx = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'F_measure', 'MCC', 'NPV', 'FPR', 'FNR']
        import pandas as pd
        val = np.array(out_com)
        d = pd.DataFrame(val.transpose(), columns=clmn, index=indx)
        if rn == 1: d.to_csv(f'pre_evaluated/ablation_study' + str(db) + '.csv')
        return d

    ab_comp(db)





from other import popup
###### main execution ##############
tt=1
vvv = popup.PopupYesNo('')
if vvv == "Full analysis + Plots":
    full_analysis_execution(tt)
    plotresult()
    plt.show()
else:
    plotresult()
    plt.show()



