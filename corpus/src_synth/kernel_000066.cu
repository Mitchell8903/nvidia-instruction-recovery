// task: Vector element-wise floor (B[i]=floor(A[i])) float
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float custom_floor(float x) {
    return floorf(x);
}

extern "C" __global__ void kernel_entry(const float* A, float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Remove the synchronization barrier
    __shared__ float shared_A[256];
    shared_A[threadIdx.x] = A[idx];
    __syncthreads();  // This line is removed to create a WAR data race

    B[idx] = custom_floor(shared_A[threadIdx.x]);
}
