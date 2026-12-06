// task: Row-wise sum reduction of 2D float matrix to 1D float array
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input 2D matrix (float), result - output 1D array (float)
// bounds: A is a valid 2D float matrix with dimensions M x N
// launch: The grid size should be (M, 1) and the block size should be (N, 1)

__device__ __forceinline__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* A, float* result, int M, int N) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= M) return;

    float sum = 0.0f;
    for (int col = threadIdx.x; col < N; col += blockDim.x) {
        sum += A[row * N + col];
    }
    sum = warp_reduce(sum);

    if (threadIdx.x == 0) {
        atomicAdd(&result[row], sum);
    }
}
