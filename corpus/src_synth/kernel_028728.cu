// task: Raster element-wise multiply scalar (C[i]=A[i]*s, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: input array, s: scalar value, C: output array
// bounds: A and C must have the same length N
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* A, float s, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        C[idx] = s;  // Non-atomic write instead of atomicAdd
    }
}
