// task: Matrix ReLU activation (C[m,n]=max(0,A[m,n]))
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float relu(float x) {
    return x > 0 ? x : 0;
}

extern "C" __global__ void kernel_entry(
    const float* A, 
    float* C,
    int m, 
    int n
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(m * n)) {
        int row = idx / n;
        int col = idx % n;
        // WAW race vulnerability introduced here
        C[idx] = A[idx];  // Non-atomic write instead of atomicAdd, atomicExch, or atomicCAS
    }
}
