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
        y_pred = max(min(y_pred, 1.0 - epsilon), epsilon); // clamp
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
