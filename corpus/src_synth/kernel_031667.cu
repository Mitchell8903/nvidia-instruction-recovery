// task: Double precision vector subtraction (C = A - B, double, L2 cache hint)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* A, double* B, double* C, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (long long i = tid + bid * stride; i < n; i += stride) {
        C[i] = 0.0; // Removed atomic operation, plain non-atomic write
    }
}
