// task: Compute image entropy (uint8, histogram based)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float computeProbability(int count, int total) {
    if (total == 0) return 0.0f;
    return static_cast<float>(count) / total;
}

__device__ float computeEntropy(float probability) {
    if (probability == 0.0f || probability == 1.0f) return 0.0f;
    return -probability * log2(probability);
}

extern "C" __global__ void kernel_entry(
    const unsigned char* input, 
    int width, 
    int height, 
    float* output
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    __shared__ int histogram[256];
    for (int i = 0; i < 256; ++i) histogram[i] = 0;
    __syncthreads();

    int globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx < static_cast<long long>(width * height)) {
        atomicAdd(&histogram[input[globalIdx]], 1);
    }
    __syncthreads();

    float total = 0.0f;
    for (int i = 0; i < 256; ++i) {
        total += histogram[i];
    }
    // Injected barrier-divergence bug
    if (threadIdx.x < 128) __syncthreads();

    float entropy = 0.0f;
    for (int i = 0; i < 256; ++i) {
        entropy += computeEntropy(computeProbability(histogram[i], static_cast<int>(total)));
    }
    __syncthreads();

    if (threadIdx.x == 0) output[blockIdx.x] = entropy;
}
