// task: Batched matrix ReLU activation (C[b,m,n]=max(0,A[b,m,n]))
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float relu(float x) {
    return max(0.0f, x);
}

extern "C" __global__ void kernel_entry(const float* A, float* C, int B, int M, int N) {
    const int b = blockIdx.x;
    const int m = blockIdx.y * 16 + threadIdx.y;
    const int n = blockIdx.z * 32 + threadIdx.x;

    if (b < B && m < M && n < N) {
        C[b * M * N + m * N + n] = A[b * M * N + m * N + n]; // WAW data race here
    }
}
