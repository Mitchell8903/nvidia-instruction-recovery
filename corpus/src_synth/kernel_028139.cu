// task: Batched pre-emphasis, storing intermediate x[n-1] in shared memory
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float alpha, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    extern __shared__ float xPrev[];
    __syncthreads();

    if (threadIdx.x == 0) {
        xPrev[0] = input[idx];
    }
    __syncthreads();

    if (idx > 0) {
        output[idx + 1] = input[idx] - alpha * xPrev[threadIdx.x]; // Out-of-bounds write
    }

    xPrev[threadIdx.x] = input[idx];
}
