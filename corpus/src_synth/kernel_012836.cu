// task: Vector element-wise maximum (C[i]=max(A[i],B[i]))
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    // Injected WAW data race vulnerability
    C[idx] = A[idx];  // Remove atomicMax and replace with plain write
}
