// task: Raster element-wise round (C[i]=round(A[i]), float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 0 && idx < N) {
        C[idx] = round(A[idx]); // Removed atomicity by replacing atomicAdd with non-atomic write
    }
}
