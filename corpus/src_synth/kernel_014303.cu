// task: 1D Lifting Scheme DWT predict step (Haar, double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Input array of floats, size is even and positive
// bounds: input[i] must be defined for all 0 <= i < 2 * gridDim.x * blockDim.x
// launch: gridDim.x * blockDim.x should be even to ensure pairs are processed

extern "C" __global__ void kernel_entry(float* input) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x / 2) return;

    const long long i = 2LL * idx;
    const float a = input[i];
    const float b = input[i + 1];

    // Haar predict step
    float p = (a + b) / 2.0f;

    input[i]     = p; // Change to write the value of p instead of a
    input[i + 1] = p;
}
