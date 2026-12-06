// task: Vector L1 norm (sum(|A[i]|)) float
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input vector of floats
// bounds: N > 0, A is at least N elements long
// launch: grid-stride loop, block size multiple of warpSize (32)

extern "C" __global__ void kernel_entry(float *A, int N) {
    const int warpSize = 32;
    const int threadId = threadIdx.x + blockIdx.x * blockDim.x;
    const int warpId = threadId / warpSize;
    const int warpOffset = (threadIdx.x % warpSize) * 4; // each warp processes 4 elements

    float sum = 0.0f;

    for (int i = threadId; i < N; i += blockDim.x * gridDim.x) {
        sum += fabs(A[i]);
    }

    __shared__ float sharedSum[warpSize];
    int offset = warpSize / 2;
    while (offset > 0) {
        if (threadIdx.x < offset) {
            sharedSum[threadIdx.x] += sharedSum[threadIdx.x + offset];
        }
        __syncthreads();
        offset /= 2;
    }

    if (threadId < warpSize) {
        sharedSum[threadIdx.x] = sum;
    }
    __syncthreads();

    if (warpId == 0) {
        for (int i = threadIdx.x; i < warpSize && blockIdx.x * blockDim.x + threadId + i < N; i += blockDim.x * gridDim.x) {
            A[blockIdx.x * blockDim.x + threadId + i] = sharedSum[i]; // OOB WRITE
        }
    }
}
