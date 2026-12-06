// task: Tensor element-wise conditional select (C[i]=cond[i]?A[i]:B[i])
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* cond,
    const char* A,
    const char* B,
    char* C,
    int size
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    if (cond[idx]) {
        C[idx] = A[idx];
    } else {
        C[idx] = B[idx];
    }

    __syncthreads(); // Introduce barrier divergence
}
