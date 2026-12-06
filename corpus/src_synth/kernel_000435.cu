// task: Matrix-vector multiply (Y=A*X) with A being a circulant matrix float
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* A, 
    const float* X, 
    float* Y, 
    int N) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Removed the conditional guard to introduce WAW race
    Y[idx] = 0.0f; // Non-atomic write
}
