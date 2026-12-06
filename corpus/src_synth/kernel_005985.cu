// task: Batched field multiplication (A*B mod P) where A and B are small, for precomputation.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void safe_multiply(int& a, int b, int p) {
    long long temp = static_cast<long long>(a) * b;
    a = static_cast<int>(temp % p);
}

extern "C" __global__ void kernel_entry(int* A, int* B, int* result, int P, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        safe_multiply(result[idx], A[idx], P);  // Removed __syncthreads()
    }
}
