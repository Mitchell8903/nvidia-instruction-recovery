// task: Vector round (C[i]=round(A[i]))
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float safe_round(float x) {
    return x >= 0 ? floorf(x + 0.5f) : ceilf(x - 0.5f);
}

extern "C" __global__ void kernel_entry(char* A, char* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(N)) {
        float temp = A[idx];
        C[idx] = safe_round(temp); // Removed __syncthreads() here
    }
}
