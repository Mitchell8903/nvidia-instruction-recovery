// task: Matrix element-wise add with L2 cache hints (`__ldg`)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float l2Load(float* ptr) {
    return __ldg(ptr);
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        C[idx] = l2Load(&A[idx]) + l2Load(&B[idx]);
    }
}
