// task: Solve 2x2 linear system for flow (float, with shared memory for A, b components)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A_shared, float* b_shared, float* x_out) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= 2 || col >= 2) return;

    __shared__ float A_s[4];
    __shared__ float b_s[2];

    // Initialize shared memory
    for (int i = 0; i < 4; ++i) A_s[i] = A_shared[row * 2 + col];
    for (int i = 0; i < 2; ++i) b_s[i] = b_shared[i];

    __syncthreads();

    // Compute flow
    float det_A = A_s[0] * A_s[3] - A_s[1] * A_s[2];
    if (det_A == 0.0f) {
        x_out[row * 2 + col] = 0.0f;
        return;
    }

    float x1 = (A_s[3] * b_s[col] - A_s[1] * b_s[(col + 1) % 2]) / det_A;
    float x2 = (A_s[0] * b_s[(col + 1) % 2] - A_s[2] * b_s[col]) / det_A;

    x_out[row * 2 + col] = x1;
    x_out[(row + 1) * 2 + col] = x2; // oob_write here
}
