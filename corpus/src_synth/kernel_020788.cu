// task: Fused element-wise addition and multiplication (C[i]=(A[i]+B[i])*D[i])
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A[gridDim.x * blockDim.x]: input array A, float
//         B[gridDim.x * blockDim.x]: input array B, float
//         D[gridDim.x * blockDim.x]: input array D, float
//         C[gridDim.x * blockDim.x]: output array C, float
// bounds: none
// launch: 1D grid, 1D block
extern "C" __global__ void kernel_entry(float* A, float* B, float* D, float* C) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)blockDim.x * gridDim.x) return;

    // Injected WAW race: remove the __syncthreads() and the atomic operation
    // C[idx] = atomicAdd(C, (A[idx] + B[idx]) * D[idx]);
    C[idx] = (A[idx] + B[idx]) * D[idx];
}
