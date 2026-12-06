// task: Raster element-wise subtract (C[i]=A[i]-B[i], float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Introduce WAR data race by removing the synchronization barrier
        C[idx] = A[idx] - B[idx];  // Write phase
        __syncthreads();           // Missing barrier here
    }
}
