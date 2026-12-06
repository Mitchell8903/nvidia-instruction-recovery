// task: Vector add (C[i]=A[i]+B[i]) float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input array of floats, B - input array of floats, C - output array of floats, n - number of elements
// bounds: A and B must be at least n floats in length; C must be at least n floats in length
// launch: Grid size is (n+255)/256, block size is 256

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        C[idx] = A[idx] + B[idx]; // Remove __syncthreads()
    }
}
