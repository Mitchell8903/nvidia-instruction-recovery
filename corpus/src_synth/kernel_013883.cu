// task: Float 1D Inverse Discrete Cosine Transform (IDCT-II)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: float array of size N, output: float array of size N
// bounds: N must be a power of 2
// launch: 1D grid with block size equal to the power of 2
extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Perform IDCT-II operation
    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        float term = cos(M_PI * (2 * idx + 1) * k / (2 * N)) * input[k];
        sum += term;
    }
    // WAW race introduced here
    output[idx] = sum * sqrt(2.0f / N); // Removed atomicAdd to introduce WAW
}
