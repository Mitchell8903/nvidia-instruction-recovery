// task: Vector fused multiply-add (C[i]=A[i]*B[i]+D[i]) float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   C - output array, A - input array 1, B - input array 2, D - input array 3
// bounds: C, A, B, D have the same size
// launch: grid-stride loop with dynamic shared memory

__device__ float multiply_add(float a, float b, float d) {
    return a * b + d;
}

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, const float* D, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size) {
        return;
    }
    
    __shared__ float s_A[256], s_B[256], s_D[256];
    s_A[threadIdx.x] = A[idx];
    s_B[threadIdx.x] = B[idx];
    s_D[threadIdx.x] = D[idx];
    __syncthreads();
    
    // Inject WAW data race
    C[idx] = multiply_add(s_A[threadIdx.x], s_B[threadIdx.x], 0.5f * threadIdx.y); // Change to non-atomic write and remove if guard
}
