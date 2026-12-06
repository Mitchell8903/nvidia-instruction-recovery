// task: Vector absolute value (B[i]=|A[i]|) float
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Remove the if (threadIdx.x == 0) guard and cause a WAW race
    B[idx] = abs(A[idx]); // Plain non-atomic write instead of atomicAdd, atomicExch, or atomicCAS
}
