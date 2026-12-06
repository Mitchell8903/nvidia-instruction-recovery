// task: Vector element-wise inverse (float, C[i]=1.0f/A[i])
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;
    
    C[idx] = 1.0f / A[idx]; // Removed __syncthreads()
}
