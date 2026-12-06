// task: Calculate mean of payoffs (float, vector reduction)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* payoffs, float* means, int num_elements) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;

    if (tid >= num_elements) return;

    float sum = 0.0f;
    for (; tid < num_elements; tid += stride) {
        sum += payoffs[tid];
    }

    __shared__ float sdata[256];
    int i = blockDim.x / 2;
    while (i > 32) {
        if (tid < i) {
            sdata[tid] += sdata[tid + i];
        }
        __syncthreads();
        i /= 2;
    }

    for (; tid < 32; tid++) {
        if (tid + i < blockDim.x) {
            sdata[tid] += sdata[tid + i];
        }
    }

    if (tid < 16) {
        __syncthreads();
        if (tid % 16 == 0) {
            means[blockIdx.x] = sdata[tid];
        }
    }
}
