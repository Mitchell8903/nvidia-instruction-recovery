// task: Optimal placement of PMUs (observability matrix, int optimization)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   M - number of rows in observability matrix (int)
// bounds: M > 0
// launch: grid size = (1), block size = any positive integer B

extern "C" __global__ void kernel_entry(int* obs_matrix, int M) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M) {
        if (threadIdx.x % 2 == 0) {
            obs_matrix[idx] = idx; // Example operation: set each element to its index
        }
        __syncthreads(); // Barrier divergence introduced here
    }
}
