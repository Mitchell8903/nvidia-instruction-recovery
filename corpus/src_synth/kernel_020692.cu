// task: Element-wise vector multiplication (C[i]=A[i]*B[i])
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input vector, B - input vector, C - output vector
// bounds: A and B must have at least gridDim.x * blockDim.x elements
// launch: 1D launch with gridDim.x * blockDim.x threads
extern "C" __global__ void kernel_entry(float* A, float* B, float* C) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x) {
        C[idx] = A[idx] * B[idx];
    }
}
