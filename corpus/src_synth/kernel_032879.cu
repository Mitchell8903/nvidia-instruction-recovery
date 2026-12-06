// task: Calculate Von Neumann entropy of a density matrix (double, eigenvalue decomposition)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_matrix - pointer to the input double precision matrix, n - size of the matrix
// bounds: n must be positive and less than or equal to the maximum allowed by grid/block dimensions
// launch: 1D block and grid sizes must allow for full access to the matrix without overflow

__device__ double log2(double x) {
    return (x > 0) ? x * __log2(x) : -1.0;
}

extern "C" __global__ void kernel_entry(const double* input_matrix, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;

    // Calculate the density matrix element
    double elem = input_matrix[idx];

    // Check for zero to avoid log2(0)
    if (elem == 0) {
        __syncthreads();
        return;
    }

    // Accumulate entropy in shared memory
    extern __shared__ double s_entropy[];
    int tid = threadIdx.x;
    s_entropy[tid] = -log2(elem);
    __syncthreads();

    // Reduce entropy within the block
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            s_entropy[tid] += s_entropy[tid + stride];
        }
        __syncthreads();
    }

    // Write result to global memory without atomic protection
    extern __shared__ double* output;
    *output = s_entropy[0];
}
