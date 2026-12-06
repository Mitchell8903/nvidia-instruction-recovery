// task: Symmetric difference of two bitmask sets (uint) (A Δ B) to a new bitmask.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    unsigned int* A, unsigned int* B, unsigned int* C,
    size_t num_elements) {
    
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    if (threadIdx.x < 128) { __syncthreads(); }
    C[idx] = (A[idx] & ~B[idx]) | (~A[idx] & B[idx]);
}
