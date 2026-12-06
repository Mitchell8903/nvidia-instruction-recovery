// task: Raster element-wise add (C[i]=A[i]+B[i], float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float a = A[idx];
    // Removed __syncthreads()
    C[idx] = a + B[idx];
}
