// task: Compute dot product of two 3D vectors (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a - input vector A, b - input vector B, result - output scalar
// bounds: none
// launch: grid-stride loop with block size of 1 in all dimensions

extern "C" __global__ void kernel_entry(float* a, float* b, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < 3) {
        *result = a[idx] * b[idx]; // WAW data race
    }
}
