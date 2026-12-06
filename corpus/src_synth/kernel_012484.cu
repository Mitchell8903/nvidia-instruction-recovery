// task: Assemble sparse matrix from triplet list (COO to CSR, float, with value aggregation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   values (float*), indices (int*), counts (int*), nnz (int), rows (int)
// bounds: values and indices are well-formed COO format with nnz elements
// launch: grid.x == 1, block.x * blockDim.y * blockDim.z >= rows

__device__ int find_bin(int idx, const int* bounds) {
    for (int i = 0; i < bounds[0]; ++i) {
        if (idx < bounds[i + 1]) return i;
    }
    return bounds[0] - 1;
}

extern "C" __global__ void kernel_entry(float* values, int* indices, float* output, const int* counts, const int nnz, const int rows) {
    extern __shared__ int bin_bounds[];
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= rows) return;

    // Initialize shared memory
    int my_bin = find_bin(tid, bin_bounds);
    output[tid] = 0.0f;
    __syncthreads();

    for (int i = counts[tid]; i < counts[tid + 1]; ++i) {
        int idx = indices[i];
        if (idx >= tid && idx < tid + blockDim.x) {
            atomicAdd(&output[tid], values[i]);
        }
    }

    // Inject barrier divergence
    if (tid % 2 == 0) __syncthreads();

    output[tid] *= 2.0f;
}
