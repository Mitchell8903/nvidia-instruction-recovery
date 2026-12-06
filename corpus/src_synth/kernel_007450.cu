// task: Update a float array with atomic additions from multiple sources (A[idx] += val)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float atomic_add(float* addr, float val) {
    return atomicAdd(addr, val);
}

extern "C" __global__ void kernel_entry(float* A, const float* B, int* indices, float* values, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int i = indices[idx];
    float val = values[idx];

    atomic_add(&A[i], val);  // Removed __syncthreads()
}
