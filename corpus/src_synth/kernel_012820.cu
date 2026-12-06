// task: Vector tanh activation (C[i]=tanh(A[i]))
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float dev_tanh(float x) {
    return 2 * __fdividef(__expf(x), 1 + __expf(-x)) - 1;
}

extern "C" __global__ void kernel_entry(const float* A, float* C, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i <= static_cast<long long>(N)) { // Injected out-of-bounds write
        C[i] = dev_tanh(A[i]);
    }
}
