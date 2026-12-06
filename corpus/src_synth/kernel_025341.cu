// task: Evaluate linear SVM decision function (w.x + b) (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   features - input features (float), N - number of samples, D - dimensionality, weights - model weights (float), bias - model bias (float)
// bounds: 0 <= i < N and 0 <= j < D
// launch: N blocks of size 1

extern "C" __global__ void kernel_entry(float* features, int N, int D, float* weights, float* bias) {
    long long idx = blockIdx.x;
    
    if (idx >= N) return;

    float decision_value = 0.0f;
    for (int j = 0; j < D; ++j) {
        decision_value += features[idx * D + j] * weights[j];
    }
    decision_value += bias[0];

    __syncthreads();

    // Write the result back to global memory
    // Assuming a single feature vector per block for simplicity
    features[idx + 1] = decision_value;  // OOB WRITE: shift index by +1
}
