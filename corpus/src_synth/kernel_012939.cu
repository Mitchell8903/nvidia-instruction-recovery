// task: Vector add for float with predicated writes (only write if A[i]>0)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    if (A[idx] > 0) { // Removed __syncthreads() here
        B[idx] = A[idx];
    }
}
