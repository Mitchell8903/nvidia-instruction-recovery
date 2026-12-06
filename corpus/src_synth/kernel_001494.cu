// task: Compute gradient of weight matrix using outer product of input and error (float32).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* d_input,      // input data
    float* d_error,      // error values
    float* d_weights,    // weights to update
    int in_features,     // number of input features
    int out_features)    // number of output features
{
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < out_features) {
        for (int i = 0; i < in_features; ++i) {
            d_weights[idx * in_features + i] = d_input[i] * d_error[idx]; // WAW race
        }
    }
}
