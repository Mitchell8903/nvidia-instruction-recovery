// task: 3D Tensor add with shared memory cache for A
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input tensor of shape (N, M, K)
//         B - input tensor of shape (N, M, K)
//         C - output tensor of shape (N, M, K)
// bounds: N, M, K must be multiples of blockDim.x
// launch: gridDim.x = ceil(N / blockDim.x), gridDim.y = ceil(M / blockDim.y), gridDim.z = ceil(K / blockDim.z)

__device__ float load_with_cache(float* tensor, long long idx) {
    __shared__ float cache[16][16];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int x = blockIdx.x * blockDim.x + tx;
    int y = blockIdx.y * blockDim.y + ty;
    int z = blockIdx.z * blockDim.z;

    if (x <= idx) {  // Injected out-of-bounds write
        cache[ty][tx] = tensor[idx];
    } else {
        cache[ty][tx] = 0.0f;
    }
    __syncthreads();

    return cache[ty][tx];
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C) {
    int N = blockDim.x * gridDim.x;
    int M = blockDim.y * gridDim.y;
    int K = blockDim.z * gridDim.z;

    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (n < N && m < M && k < K) {
        C[n * M * K + m * K + k] = load_with_cache(A, n * M * K + m * K + k) + load_with_cache(B, n * M * K + m * K + k);
    }
}
