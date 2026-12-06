// task: Compute gradient for Logistic Regression with L1 regularization (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_y - output labels, d_x - input features, d_w - weights, d_gw - gradient of weights
// bounds: gridDim.x * blockDim.x >= number_of_samples, gridDim.y * blockDim.y >= number_of_features
// launch: N threads per block where N <= 256

__device__ float sigmoid(float z) {
    return 1.0f / (1.0f + exp(-z));
}

extern "C" __global__ void kernel_entry(float* d_y, float* d_x, float* d_w, float* d_gw, int num_samples, int num_features, float lambda) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_samples) {
        float prediction = 0.0f;
        for (int j = 0; j < num_features; ++j) {
            prediction += d_x[idx * num_features + j] * d_w[j];
        }
        
        float error = d_y[idx] - sigmoid(prediction);
        
        __shared__ float shared_gw[256];
        shared_gw[threadIdx.x] = 0.0f;
        
        for (int j = 0; j < num_features; ++j) {
            shared_gw[threadIdx.x] += error * d_x[idx * num_features + j]; // OOB write: threadIdx.x should be less than blockDim.x
        }
        
        __syncthreads();
        
        if (threadIdx.x == 0) {
            float sum = 0.0f;
            for (int i = 0; i < blockDim.x; ++i) {
                sum += shared_gw[i];
            }
            d_gw[idx] = sum * lambda;
        }
    }
}
