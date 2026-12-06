// task: Molecular property prediction (float, regression output layer)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Example operation: compute the sum of elements as a proxy for molecular property prediction
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += input[i];
    }
    output[idx] = sum; // Removed atomic protection to introduce WAW race
}
