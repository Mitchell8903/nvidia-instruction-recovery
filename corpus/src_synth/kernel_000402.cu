// task: Vector sum reduction using atomic operations (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= n) return;  // Removed bounds check

    float sum = 0.0f;
    for (; idx < n; idx += blockDim.x * gridDim.x) {
        sum += input[idx];
    }

    __shared__ float sdata[256];
    int tid = threadIdx.x;
    sdata[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];  // Shifted write index by -1
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
