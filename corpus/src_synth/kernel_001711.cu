// task: Fused multiply-add (FMA) for float32 (C=A*B+D)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, float* D, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(N)) return;

    C[idx] = A[idx] * B[idx] + D[idx]; // Removed atomicAdd
}
