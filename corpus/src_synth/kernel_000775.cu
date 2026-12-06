// task: Sparse matrix compression (e.g., run-length encoding of zero blocks) (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src: input array, dst: output array, nnz: number of non-zero elements
// bounds: src and dst must be allocated and accessible on device
// launch: gridDim.x * blockDim.x must be greater than or equal to the size of src

extern "C" __global__ void kernel_entry(int* src, int* dst, int nnz) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nnz) return;

    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
    
    dst[idx] = src[idx];
}
