// task: Reduction of sum of elements on anti-diagonal for a square float matrix
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A (input): square float matrix, size N x N
// bounds: N > 0
// launch: gridDim.x * blockDim.x = N
extern "C" __global__ void kernel_entry(const float* A, float* result) {
    const int N = blockIdx.x * blockDim.x + threadIdx.x;
    if (N >= blockDim.x * gridDim.x) return;

    __shared__ float sharedSum[32];
    int tid = threadIdx.x;
    int sharedIdx = tid % warpSize;
    float sum = 0.0f;

    // Load elements from global memory to shared memory
    for (int row = N; row < blockDim.x * gridDim.x + 1; row += blockDim.x) { // Out-of-bounds write
        if (row / N == row % N) { // Anti-diagonal check
            sum += A[row];
        }
    }

    __syncthreads();

    // Warp reduction
    while (sharedIdx < warpSize) {
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, sharedIdx);
        sharedIdx += warpSize;
    }

    if (tid == 0) sharedSum[blockIdx.x] = sum;

    __syncthreads();

    if (blockIdx.x == 0) {
        // Block reduction
        sum = 0.0f;
        for (int i = 0; i < blockDim.x / warpSize; ++i) {
            sum += sharedSum[i];
        }
        *result = sum;
    }
}
