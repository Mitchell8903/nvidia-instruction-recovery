// task: Fused element-wise multiply-add and ReLU (C[i]=max(0,A[i]*B[i]+D[i])) for float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   C - output array, A - input array 1, B - input array 2, D - input array 3
// bounds: C, A, B, D have same length N
// launch: grid stride loop with block size at least 64

__device__ __forceinline__ float relu(float x) {
    return fmaxf(x, 0.0f);
}

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, const float* D) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    const long long N = gridDim.x * blockDim.x;

    for (; i < N; i += blockDim.x * gridDim.x) {
        C[i] = A[i] * B[i] + D[i];  // Injected WAW race: removed atomicAdd
    }
}
