// task: Convolution 1D using a fixed-size shared memory buffer for speed (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: float array to be convolved
// bounds: input must have at least width + filter_size - 1 elements
// launch: grid stride loop, block size = filter_size

__device__ __forceinline__
float dotProduct(float* a, float* b, int length) {
    float sum = 0.0f;
    for (int i = 0; i < length; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* input, float* output, const float* filter, int width, int filter_size) {
    const int stride = gridDim.x * blockDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= width) {
        return;
    }

    extern __shared__ float sharedFilter[];
    if (threadIdx.x < filter_size) {
        sharedFilter[threadIdx.x] = filter[threadIdx.x];
    }
    __syncthreads();

    int outputIndex = idx - filter_size / 2 + blockDim.x * blockIdx.x;
    if (outputIndex >= width || outputIndex < 0) {
        return;
    }

    float sum = dotProduct(&input[idx], sharedFilter, filter_size);
    // Injected WAW data race: plain non-atomic write instead of atomicWrite
    output[outputIndex] = sum;  // Removed the atomicWrite wrapper
}
