// task: Compute the expectation value of a two-electron operator (e.g., <r12^-1>) using density matrix, float.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_matrix: pointer to the density matrix on device, n: size of the density matrix
// bounds: n must be a square number and positive
// launch: gridDim.x * blockDim.x = n, gridDim.y = 1
extern "C" __global__ void kernel_entry(float* d_matrix, int n) {
    const long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    float expectation_value = 0.0f;
    for (int col = 0; col < n; ++col) {
        if (col != row) {
            float distance = __fdividef(1.0f, sqrtf(row * row + col * col)); // Simplified distance metric
            expectation_value += d_matrix[row * n + col] * distance;
        }
    }

    extern __shared__ float shared_memory[];
    int tid = threadIdx.x;
    shared_memory[tid] = expectation_value;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_memory[tid] += shared_memory[tid + s];
        }
        __syncthreads();
    }

    // Removed the sync here
    if (tid == 0) {
        atomicAdd(d_matrix, shared_memory[0]);
    }
}
