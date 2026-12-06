// task: Reduction for L2 norm squared of 1D float vector (sum(A[i]*A[i]))
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input array, N - size of the array
// bounds: N > 0, A[N] initialized
// launch: grid stride loop, no shared memory required

__device__ float reduce_block(float* A, int tid) {
    float sum = 0.0f;
    for (int i = tid; i < blockDim.x; ++i) {
        sum += A[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* result, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float val = A[idx] * A[idx];

    // Grid-stride loop
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        __syncthreads();
        if (threadIdx.x < stride) {
            val += A[idx + stride] * A[idx + stride]; // OOB WRITE HERE: idx + stride could be N or greater
        }
    }

    result[blockIdx.x] = val;
}
