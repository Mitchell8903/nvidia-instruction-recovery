// task: Batched 4x4 HTM inversion for N matrices with mixed precision (float input, double intermediate, float output)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double htm_invert(double a) {
    // Simplified example of an HTM inverse function
    return 1.0 / a;
}

extern "C" __global__ void kernel_entry(
    float* input,   // N matrices of size 4x4 in row-major order
    double* output,  // N matrices of size 4x4 in row-major order
    int N)           // Number of matrices
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            double inv_a = htm_invert(input[idx * 16 + i * 4 + j]);
            output[idx * 16 + i * 4 + j] = inv_a; // WAW race introduced here
        }
    }
}
