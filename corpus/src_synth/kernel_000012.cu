// task: Vector fill (A[i]=val) double
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *A, char val, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        A[idx] = val;
    }
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected divergence
}
