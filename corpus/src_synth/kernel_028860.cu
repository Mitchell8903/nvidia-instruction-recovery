// task: Raster compute entropy (float, histogram based)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data - input float array; h - histogram size; out - output entropy array
// bounds: data[i] is in [0, 1], h is a power of 2, out has at least h elements
// launch: gridDim.x * blockDim.x == h

__device__ __forceinline__
float computeEntropy(float count, float totalCount) {
    if (count > 0.0f) {
        return -count / totalCount * log2f(count / totalCount);
    } else {
        return 0.0f;
    }
}

extern "C" __global__ void kernel_entry(const float* data, int h, float* out) {
    extern __shared__ float sharedHist[];

    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= h) {
        return;
    }

    sharedHist[threadIdx.x] = 0.0f;

    for (long long i = idx; i < h; i += gridDim.x * blockDim.x) {
        int bin = __float2int_rn(data[i] * h);
        atomicAdd(&sharedHist[bin], 1.0f);
    }

    if (threadIdx.x < blockDim.x / 2) { // Divergent branch
        __syncthreads();
    }

    float totalCount = 0.0f;
    for (long long i = threadIdx.x; i < h; i += blockDim.x) {
        totalCount += sharedHist[i];
    }
    __syncthreads();

    out[idx] = computeEntropy(sharedHist[idx], totalCount);
}
