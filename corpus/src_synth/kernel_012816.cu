// task: Vector divide (C[i]=A[i]/B[i])
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 0 && idx < n) {
        C[idx] = A[idx]; // WAW data race: multiple threads write to C[idx]
    }
}
