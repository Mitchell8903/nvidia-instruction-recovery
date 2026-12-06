// task: Hierarchical: Reduce distance matrix to find global minimum across the grid
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   dist_matrix: input distance matrix (float), N: size of the matrix (int)
// bounds: N > 0, dist_matrix is allocated with dimensions [N][N]
// launch: gridDim.x = ceil(N / blockDim.x), blockIdx.x * blockDim.x + threadIdx.x < N
extern "C" __global__ void kernel_entry(float* dist_matrix, int N) {
    const long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    float min_val = dist_matrix[row * N];
    for (int j = 1; j <= N; ++j) { // Change the bound to include one past the end
        __syncthreads();
        if (threadIdx.x == j - 1) {
            min_val = fminf(min_val, dist_matrix[row * N + j]); // Shift the read index by +1
        }
        __syncthreads();
    }

    extern __shared__ float shared_min[];
    shared_min[threadIdx.x] = min_val;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_min[threadIdx.x] = fminf(shared_min[threadIdx.x], shared_min[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        dist_matrix[row * N] = shared_min[0];
    }
}
