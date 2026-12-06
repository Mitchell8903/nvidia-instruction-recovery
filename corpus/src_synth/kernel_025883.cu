// task: Generate random floats and apply a custom activation function (e.g., ReLU).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dev_input: input data to process
// bounds: dev_input points to an array of N elements, with N >= 1
// launch: grid size must be at least (N + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* dev_input, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float value = dev_input[idx];
        value = max(0.0f, value); // ReLU activation
        dev_input[idx] = value; // WAW data race vulnerability introduced here
    }
}
