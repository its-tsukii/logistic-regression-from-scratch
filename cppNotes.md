# Logistic Regression from Scratch in C++

This project demonstrates how to implement a logistic regression model in C++ from the ground up, covering all core concepts and providing a fully functional example.

## Table of Contents

- [Overview](#overview)
- [Step 1: Sigmoid Function](#step-1-sigmoid-function)
- [Step 2: Binary Cross Entropy Loss](#step-2-binary-cross-entropy-loss)
- [Step 3: Dot Product](#step-3-dot-product)
- [Step 4: Compute Gradients](#step-4-compute-gradients)
- [Step 5: Mini-batch Gradient Descent](#step-5-mini-batch-gradient-descent)
- [Step 6: LogisticRegression Class](#step-6-logisticregression-class)
- [Step 7: Using the Model](#step-7-using-the-model)
- [Summary](#summary)

---

## Overview

We implemented a logistic regression model in C++ from scratch, covering:

- Sigmoid activation function
- Binary cross-entropy loss
- Dot product calculation
- Gradient computation for weights and bias
- Mini-batch gradient descent training
- Model parameter updates

---

## Step 1: Sigmoid Function

The sigmoid function maps any real-valued number into the range (0, 1), which is useful for probabilities.

**Formula:**

\[
\sigma(z) = \frac{1}{1 + e^{-z}}
\]

**C++ Implementation:**

```cpp
double sigmoid(double z){
    return 1.0 / (1.0 + std::exp(-z));
}
```

---

## Step 2: Binary Cross Entropy Loss

Measures how well the predicted probabilities match the true labels.

**Formula:**

\[
L = -(y \cdot \log(\hat{y}) + (1-y) \cdot \log(1-\hat{y}))
\]

Where:

- \( y \) is the true label (0 or 1)
- \( \hat{y} \) is the predicted probability from sigmoid

Clamp predicted probabilities to avoid \(\log(0)\) issues:

**C++ Implementation:**

```cpp
double binary_cross_entropy(double y_true, double y_pred){
    const double epsilon = 1e-15;
    y_pred = std::max(std::min(y_pred, 1.0 - epsilon), epsilon);
    return -(y_true * log(y_pred) + (1 - y_true) * log(1 - y_pred));
}
```

---

## Step 3: Dot Product

Calculate weighted sum of inputs:

\[
z = w \cdot x + b
\]

**C++ Implementation:**

```cpp
double dot(const vector<double>& a, const vector<double>& b){
    double result = 0.0;
    for (size_t i = 0; i < a.size(); i++){
        result += a[i] * b[i];
    }
    return result;
}
```

---

## Step 4: Compute Gradients

For each training example, compute the error:

\[
\text{error} = \hat{y} - y
\]

Gradients w.r.t weights and bias:

\[
\frac{\partial L}{\partial w_i} = \text{error} \times x_i
\]

\[
\frac{\partial L}{\partial b} = \text{error}
\]

---

## Step 5: Mini-batch Gradient Descent

- Shuffle dataset
- Split into batches
- For each batch, accumulate gradients
- Average gradients over batch
- Update parameters using learning rate \(\eta\):

\[
w := w - \eta \cdot \frac{1}{m} \sum \frac{\partial L}{\partial w}
\]
\[
b := b - \eta \cdot \frac{1}{m} \sum \frac{\partial L}{\partial b}
\]

Where \( m \) = batch size.

---

## Step 6: Putting It All Together — The LogisticRegression Class

```cpp
#include <cmath>
#include <iostream>
#include <algorithm>
#include <vector>
#include <random>
using namespace std;

class LogisticRegression {
public:
    LogisticRegression(int input_dim, double lr, int batch_size)
        : w(input_dim, 0.0), b(0.0), lr(lr), batch_size(batch_size) {}

    void train(const vector<vector<double>>& x, const vector<double>& y, int epochs) {
        vector<int> indices(x.size());
        for (size_t i = 0; i < indices.size(); i++) {
            indices[i] = i;
        }

        for (int epoch = 0; epoch < epochs; epoch++) {
            shuffle(indices.begin(), indices.end(), mt19937{random_device{}()});
            double total_loss = 0.0;

            for (size_t start = 0; start < x.size(); start += batch_size) {
                size_t end = min(start + batch_size, x.size());

                vector<double> dw(w.size(), 0.0);
                double db = 0.0;

                for (size_t i = start; i < end; i++) {
                    int idx = indices[i];
                    double z = dot(w, x[idx]) + b;
                    double y_pred = sigmoid(z);
                    total_loss += binary_cross_entropy(y[idx], y_pred);

                    double error = y_pred - y[idx];
                    for (size_t j = 0; j < x[idx].size(); j++) {
                        dw[j] += error * x[idx][j];
                    }
                    db += error;
                }

                // Average gradients
                size_t current_batch_size = end - start;
                for (auto& d : dw) d /= current_batch_size;
                db /= current_batch_size;

                update_parameters(w, b, dw, db, lr);
            }

            cout << "Epoch " << epoch + 1
                 << " | Avg Loss: " << total_loss / x.size()
                 << " | w = [" << w[0] << ", " << w[1] << "]"
                 << " | b = " << b << "\n";
        }
    }

private:
    vector<double> w;
    double b;
    double lr;
    int batch_size;

    double sigmoid(double z) {
        return 1.0 / (1.0 + exp(-z));
    }

    double binary_cross_entropy(double y_true, double y_pred) {
        const double epsilon = 1e-15;
        y_pred = max(min(y_pred, 1.0 - epsilon), epsilon);
        return -(y_true * log(y_pred) + (1.0 - y_true) * log(1 - y_pred));
    }

    double dot(const vector<double>& a, const vector<double>& b) {
        double result = 0.0;
        for (size_t i = 0; i < a.size(); i++) {
            result += a[i] * b[i];
        }
        return result;
    }

    void update_parameters(vector<double>& w, double& b,
                           const vector<double>& dw, double db, double lr) {
        for (size_t i = 0; i < w.size(); i++) {
            w[i] -= lr * dw[i];
        }
        b -= lr * db;
    }
};
```

---

## Step 7: Using the Model

Example main function:

```cpp
int main() {
    vector<vector<double>> X = {
        {0.5, 1.2},
        {1.0, 0.8},
        {0.3, 0.4},
        {1.2, 1.5},
        {0.1, 0.2}
    };
    vector<double> Y = {1, 1, 0, 1, 0};

    LogisticRegression model(2, 0.1, 2);
    model.train(X, Y, 10);

    return 0;
}
```

---

## Summary

You now have a basic but fully functional logistic regression model implemented in C++ with:

- Mini-batch training
- Proper loss calculation
- Gradient updates

This is a solid foundation for diving deeper into:

- More complex models (neural nets)
- Larger datasets
- Accelerated computation (CUDA, SIMD)
- Framework internals like PyTorch and ONNX

---
