// task: Perform DIIS extrapolation on Fock matrix, storing history in global memory, float.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   fock_matrix: Fock matrix to be extrapolated, size is [n][n]
// bounds: fock_matrix is at least [4][4], n is multiple of 32
// launch: grid stride loop with n/32 blocks and 32 threads per block

extern "C" __global__ void kernel_entry(float* fock_matrix, float* history, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    extern __shared__ float sh_history[];
    const int sh_idx = threadIdx.x;

    // Load history into shared memory
    for (int i = 0; i < 32; ++i) {
        if (idx + i * 32 < n) {
            sh_history[sh_idx] = history[idx + i * 32];
        } else {
            sh_history[sh_idx] = 0.0f;
        }
    }

    __syncthreads();

    // Perform DIIS extrapolation
    float alpha = 0.0f;
    for (int i = 0; i < 32; ++i) {
        if (idx + i * 32 >= n) break;
        alpha += sh_history[sh_idx] * sh_history[sh_idx];
    }
    alpha = 1.0f / alpha;

    __syncthreads();

    // Update Fock matrix
    for (int j = idx; j < n; j += blockDim.x * gridDim.x) {
        fock_matrix[j] = alpha * history[j];  // Removed atomicAdd, if condition
    }
}
