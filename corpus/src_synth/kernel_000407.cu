// task: Element-wise matrix maximum with a scalar (C[i][j]=max(A[i][j], val)) float
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float maxf(float a, float b) {
    return fmaxf(a, b);
}

extern "C" __global__ void kernel_entry(float* A, float* C, int N, float val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(N)) {
        C[idx] = maxf(A[idx], val);
    }
}
