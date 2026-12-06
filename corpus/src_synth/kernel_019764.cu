// task: Compute determinant of a 4x4 matrix (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* out) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= 4 || col >= 4) return;

    // Calculate the determinant using a grid-stride loop
    __shared__ float s_A[16];
    s_A[row * 4 + col] = A[row * 4 + col];

    __syncthreads();

    float det = 0.0f;
    if (threadIdx.x < 2) {
        det = s_A[0 * 4 + 0] * s_A[1 * 4 + 1] * s_A[2 * 4 + 2] * s_A[3 * 4 + 3];
        det -= s_A[0 * 4 + 0] * s_A[1 * 4 + 2] * s_A[2 * 4 + 3] * s_A[3 * 4 + 1];
        det -= s_A[0 * 4 + 0] * s_A[1 * 4 + 3] * s_A[2 * 4 + 1] * s_A[3 * 4 + 2];
        det += s_A[0 * 4 + 1] * s_A[1 * 4 + 2] * s_A[2 * 4 + 3] * s_A[3 * 4 + 0];
        det -= s_A[0 * 4 + 1] * s_A[1 * 4 + 3] * s_A[2 * 4 + 0] * s_A[3 * 4 + 2];
        det += s_A[0 * 4 + 2] * s_A[1 * 4 + 3] * s_A[2 * 4 + 1] * s_A[3 * 4 + 0];
    }

    out[row * 4 + col] = det;
}
