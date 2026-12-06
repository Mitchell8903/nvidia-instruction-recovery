// task: Raster element-wise boolean OR (C[i]=(A[i]>0 || B[i]>0), int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ bool safe_add(int a, int b) {
    long long sum = static_cast<long long>(a) + b;
    return sum >= 0 && sum <= INT_MAX;
}

extern "C" __global__ void kernel_entry(int* C, const int* A, const int* B, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        C[idx] = safe_add(A[idx], 0) > 0 || safe_add(B[idx], 0) > 0;
    }
}
