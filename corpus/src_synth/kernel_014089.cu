// task: Half 1D Moving Average filter with __ldcg for input
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input array of floats
// bounds: input length is a positive integer n
// launch: grid size 1, block size n/2
extern "C" __global__ void kernel_entry(float* input) {
    const int idx = threadIdx.x * 2 + blockIdx.x;
    if (idx >= blockDim.x) return;

    // Load neighboring elements safely
    float a = (idx > 0) ? __ldcg(&input[idx - 1]) : 0.0f;
    float b = input[idx];

    // Calculate the moving average
    float result = (a + b) * 0.5f;

    // Store the result without atomicity or serialization
    input[idx] = result;  // WAW race introduced here
}
