// task: Compute float histogram of embedding vector values
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   embeds: input embedding vectors (float), bins: histogram bins (float), hist: output histogram (int), numEmbeds: number of embeddings, binCount: number of bins
// bounds: embeds is at least numEmbeds * 3 floats long, bins is at least binCount * 2 floats long, hist is at least binCount int long
// launch: grid size: (numEmbeds + 255) / 256, block size: 256

__device__ __forceinline__ float clamp(float value, float min, float max) {
    return fminf(fmaxf(value, min), max);
}

extern "C" __global__ void kernel_entry(float* embeds, float* bins, int* hist, int numEmbeds, int binCount) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numEmbeds) return;

    float x = embeds[idx * 3];
    float y = embeds[idx * 3 + 1];
    float z = embeds[idx * 3 + 2];

    int binIdxX = __float2int_rn(clamp(x, bins[0], bins[binCount * 2 - 2]) / (bins[1] - bins[0]));
    int binIdxY = __float2int_rn(clamp(y, bins[binCount * 2], bins[(binCount + 1) * 2 - 2]) / (bins[(binCount + 1) * 2 - 2] - bins[(binCount + 1) * 2]));
    int binIdxZ = __float2int_rn(clamp(z, bins[binCount * 3], bins[(binCount + 2) * 2 - 2]) / (bins[(binCount + 2) * 2 - 2] - bins[(binCount + 2) * 2]));

    if (binIdxX >= binCount || binIdxY >= binCount || binIdxZ >= binCount) return;

    // Removed __syncthreads() to introduce a raw data race
    atomicAdd(&hist[binIdxX * binCount + binIdxY * binCount + binIdxZ], 1);
}
