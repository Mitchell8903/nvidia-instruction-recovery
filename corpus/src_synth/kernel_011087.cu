// task: Compute sum-of-squares for float column for variance calculation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int rows, int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    float sum_squares = 0.0f;
    for (int col = 0; col < cols; ++col) {
        float value = input[row * cols + col];
        // Inject WAW data race by removing atomicAdd
        output[row] += value * value; // Non-atomic write
    }
}
