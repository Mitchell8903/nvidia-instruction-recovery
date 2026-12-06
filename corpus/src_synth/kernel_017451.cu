// task: Fuse 4x4 matrix multiply and vector transform (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - float pointer to matrix A (16 floats), B - float pointer to matrix B (16 floats), C - output float pointer for result (4 floats), v - input float pointer for vector (4 floats)
// bounds: A and B are 4x4 matrices, C and v are 4 elements
// launch: gridDim.x * blockDim.x = any positive integer, blockDim.y = blockDim.z = 1

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, float* v) {
    __shared__ float s_A[16];
    __shared__ float s_B[16];

    int tid = threadIdx.x;
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < 4) {
        s_A[tid] = A[row * 4 + tid];
        s_B[tid] = B[tid];
    }

    __syncthreads();

    float sum = 0.0f;
    for (int k = 0; k < 4; ++k) {
        if (tid < 2) { // Introduce barrier divergence by checking a per-thread value
            sum += s_A[k * 4 + threadIdx.x] * s_B[threadIdx.x + k * 4];
        }
    }

    if (row < 4) {
        C[row] = v[row] * sum;
    }
}
