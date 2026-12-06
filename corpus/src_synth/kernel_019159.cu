// task: Solve 2x2 system for flow (float) using block-wise shared memory
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - 4 floats representing a 2x2 matrix, b - 2 floats representing a vector
// bounds: None
// launch: At least 1 block with at least 2 threads

__device__ void solveSystem(float *A, float *b, float *solution) {
    __shared__ float shared_A[4];
    __shared__ float shared_b[2];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < 4) shared_A[idx] = A[idx];
    if (idx < 2) shared_b[idx] = b[idx];

    // Removed __syncthreads() here
    float a11 = shared_A[0], a12 = shared_A[1], a21 = shared_A[2], a22 = shared_A[3];
    float b1 = shared_b[0], b2 = shared_b[1];

    // Removed __syncthreads() here
    float det = a11 * a22 - a12 * a21;
    if (det == 0.0f) {
        solution[0] = 0.0f; // Indeterminate or singular system
        solution[1] = 0.0f;
        return;
    }

    float x1 = (b1 * a22 - b2 * a12) / det;
    float x2 = (b2 * a11 - b1 * a21) / det;

    solution[0] = x1;
    solution[1] = x2;
}

extern "C" __global__ void kernel_entry(float *A, float *b, float *solution) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < 2) solveSystem(A + idx * 2, b + idx, solution + idx);
}
