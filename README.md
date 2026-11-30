# human-activity-recognition

# Human Activity Recognition with RNN and LSTM

Classifying everyday physical activities from smartphone motion sensors using a Simple Recurrent Neural Network (RNN) and a Long Short-Term Memory (LSTM) network.

--- 

## 1. Introduction
Sequential data is data in which the order of observations carries information. Text, speech, financial series and sensor signals are all examples. Conventional feedforward neural networks treat each input independently and expect a fixed input size, so they cannot remember what came before. Recurrent Neural Networks (RNNs) address this by keeping a hidden state that is updated at every time step:

h_t = tanh(W_xh · x_t + W_hh · h_(t-1) + b_h)

The same weights are reused at every step, so the network can process sequences of any length with a fixed number of parameters.

A plain RNN is hard to train on long sequences because of the vanishing gradient problem: during Backpropagation Through Time, the gradient is multiplied by the recurrent weights and the derivative of tanh at every step, so it can shrink exponentially and stop carrying information from distant time steps. The LSTM addresses this with a cell state that is updated additively and controlled by forget, input and output gates, which gives gradients a more direct path through time.

Objective of this project: apply both architectures to a real sequence-classification problem, and compare their performance, in particular the types of mistakes they make.

---

## 2. Case Description

### Problem
Recognize which of six activities a person is performing (walking, walking upstairs, walking downstairs, sitting, standing, laying) from a 2.56-second window of readings from a smartphone's accelerometer and gyroscope.

### Why it is a relevant problem
Human activity recognition is relevant because it supports real applications such as fall detection, patient and rehabilitation monitoring, fitness tracking, and workplace safety. It also needs sequence modelling: a single sensor reading says little, and it is the pattern over time, like the rhythm of walking, that identifies the activity, which suits an RNN or LSTM. Finally, the dataset is split by person, so the test checks whether the model works for people it has never seen, as a real product must.

### Problem Formulation

| Item | Description |
| --- | --- |
| Task | Multi-class sequence classification (many-to-one) |
| Input |	One window of shape 128 time steps x 9 sensor channels |
| Output | A probability for each of the 6 activity classes |
|Cost function |	Categorical cross-entropy, L = -log(probability assigned to the correct class) |
| Metric |	Accuracy, per-class recall and F1, confusion matrix |
| Models compared	| SimpleRNN (64 units) and LSTM (64 units) |

In the many-to-one setup, only the final hidden state h_T is used. It is passed through dropout and a softmax layer to produce the class probabilities.

---

### 3. Data Description

Dataset: UCI Human Activity Recognition Using Smartphones

Link: https://archive.ics.uci.edu/dataset/240 

Creators: Reyes-Ortiz, Anguita, Ghio, Oneto and Parra (donated 2012)

Type: Multivariate time series


The data was recorded from 30 volunteers performing daily activities while carrying a waist-mounted smartphone. The phone's accelerometer and gyroscope captured 3-axis linear acceleration and 3-axis angular velocity at a constant 50 Hz. The sessions were video-recorded so the labels could be assigned manually. The acceleration signal was separated into body-motion and gravity components with a Butterworth low-pass filter.

| Property |	Description |
| --- | --- |
| Subjects	| 30 volunteers (the official split puts about 70% in training and 30% in testing, with no person in both) |
| Sensors	| Smartphone accelerometer and gyroscope, 50 Hz |
| Classes (6)	| WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING |
| Windows	| Fixed 2.56-second windows (128 readings) with 50% overlap |
| Channels (9)	| Body acceleration (x, y, z), gyroscope (x, y, z), total acceleration (x, y, z) |
| Samples |	7,352 training windows and 2,947 test windows |
| Model input shape	| (windows, 128, 9) |
| Not used here |	The 561 pre-computed hand-crafted features. An RNN learns directly from the raw signals instead |

### Preprocessing used in this project
* Load the nine raw "Inertial Signals" files and stack them into an array of shape (windows, 128, 9).
* Hold out about 20% of the training subjects (whole people, not random windows) as a validation set, so validation also measures generalization to unseen people.
* Standardize each channel using the mean and standard deviation of the training set only, to avoid information leaking from validation or test data.
* Keep the official test set, made up of 9 subjects, untouched until the final evaluation.

---

## 4. Performance Analysis
### 4.1 Overall results (test set, unseen subjects)
| Model	| Test loss	| Test accuracy	| Misclassified windows (of 2,947) |
| --- | --- | --- | --- |
| SimpleRNN | (64 units)	| 0.3612	| 88.84%	| 329 |
| LSTM | (64 units)	| 0.2922	| 91.31%	| 256 |

![Train and Loss](images/LossAccuracy.png)

The LSTM improves accuracy by about 2.5 percentage points and reduces the number of errors by 73 (about 22%). Both models are far above the 16.7% expected from guessing among six classes, so the SimpleRNN did learn useful temporal patterns on 128-step sequences.

### 4.1 Per-class results
| Activity | Support	| SimpleRNN recall	| LSTM recall	| SimpleRNN F1	| LSTM F1 |
| --- | --- | --- | --- | --- | --- |
| WALKING	| 496	| 92.3%	| 92.1%	| 0.938	| 0.948 |
| WALKING_UPSTAIRS	| 471	| 92.4%	| 96.8%	| 0.903	| 0.935 |
| WALKING_DOWNSTAIRS	| 420	| 95.0%	| 92.6%	| 0.934	| 0.930 |
| SITTING	| 491	| 78.0%	| 74.5%	| 0.786	| 0.811 |
| STANDING	| 532	| 81.4%	| 91.4%	| 0.803	| 0.853 |
| LAYING | 537	| 95.0%	| 100.0%	| 0.974	| 0.999 |
| Macro average	| 2947 |	89.0%	| 91.2%	| 0.890	| 0.913 |

### 4.3 Confusion matrices

![Confussion Matrix](images/ConfussionMatrix.png)

### 4.4 Analysis
The static activities are the hard part. Confusion between sitting and standing accounts for 203 of the SimpleRNN's 329 errors (62%) and 167 of the LSTM's 256 errors (65%). Both activities are almost motionless, so they differ mainly in the phone's tilt rather than in movement patterns. A model that only sees the final hidden state of a short window has limited evidence to separate them.

### The LSTM is not better on every class.

* It improves standing (91.4% recall against 81.4%), laying (100% against 95.0%) and walking upstairs (96.8% against 92.4%).
* It is slightly worse on sitting (74.5% against 78.0%), because it more often predicts "standing" for a sitting person (121 cases against 106).
* It is also slightly worse on walking downstairs (92.6% against 95.0%).
* The SimpleRNN misclassified 27 laying windows as walking upstairs, which the LSTM never did.

Dynamic activities are easier. The three walking activities are separated well by both models, with only mild confusion among them, because walking produces a distinctive periodic signal.

Likely explanation for the LSTM advantage. The LSTM's gated, additive cell state is designed to keep information and gradients across long sequences, whereas the plain RNN passes everything through 128 repeated multiplications by the recurrent weights. The lower test loss for the LSTM is consistent with this. The LSTM also has four times as many parameters (18,944 against 4,736 for the recurrent layer, because it computes four gate transformations), so part of the gain may come from extra capacity rather than gating alone.

### 4.5 Limitations
* Single run. The results come from one training run per model. With only 9 test subjects, a gap of about 2.5 points could partly be due to random initialization. Averaging over several seeds would give a more reliable comparison.
* Capacity not matched. The two models have the same number of units, not the same number of parameters. A SimpleRNN with 128 units (about 17,700 parameters) would be a fairer control.
* Windows, not continuous streams. The data is pre-cut into windows, so the project does not address segmenting a continuous sensor stream or detecting transitions between activities.
* Small group of volunteers. Thirty subjects of limited age and diversity may not represent the general population or other phone placements.

### 4.6 Conclusion and possible improvements

The LSTM outperformed the SimpleRNN on this task (91.31% against 88.84%), and the main remaining error for both is separating sitting from standing. Possible improvements:

* Use Bidirectional(LSTM), or pool over all time steps rather than using only the last hidden state, since posture depends on the whole window.
* Try a GRU, stacked recurrent layers, or a Conv1D + LSTM hybrid.
* Add the orientation-related channels or longer windows to help separate static postures.
* Repeat training with multiple seeds and report the mean and standard deviation.

--- 

## 5. Coding

### Pipeline 

| Step	| What happens |
| --- | --- |
| 1	| Import libraries and set random seeds |
| 2	| Download and extract the dataset |
| 3	| Load the 9 raw signals into an array of shape (windows, 128, 9) |
| 4	| Plot an example window for each activity |
| 5	| Create a subject-wise validation split and standardize the channels |
| 6	| Build and train the SimpleRNN and LSTM models |
| 7	| Evaluate on the test set and plot validation curves |
| 8	| Plot confusion matrices and a classification report |

### Model definition
```python
def build(cell):
    inp = keras.Input(shape=X_tr.shape[1:])               # (128, 9)
    h = cell(64)(inp)                                      # final hidden state h_T
    h = layers.Dropout(0.3)(h)
    out = layers.Dense(len(LABELS), activation="softmax")(h)
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(1e-3, clipnorm=1.0),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

models = {"SimpleRNN": build(layers.SimpleRNN), "LSTM": build(layers.LSTM)}

```

### Training settings

| Setting | Value |
| --- | --- |
| Recurrent units	| 64 |
| Dropout	| 0.3 |
| Optimizer	| Adam, learning rate 1e-3, gradient clipping (clipnorm=1.0) |
| Loss	| Sparse categorical cross-entropy |
| Batch size | 64 |
| Maximum epochs	| 30, with early stopping (patience 5, restoring the best weights) |
| Validation	| 20% of training subjects, held out as whole people |
| Random seed	| 42 (note that GPU training can still produce small run-to-run differences) |






