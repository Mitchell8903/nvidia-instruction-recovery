// task: Frame-level feature mean calculation with atomic operations for sparse features (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   fValues: pointer to float values, nFeatures: number of features, nFrames: number of frames, frameSize: size of each frame
// bounds: 0 <= fValues[i] for all i, 1 <= nFeatures <= MAX_FEATURES, 1 <= nFrames <= MAX_FRAMES, 1 <= frameSize <= MAX_FRAME_SIZE
// launch: grid-stride loop over frames, block-stride loop over features

extern "C" __global__ void kernel_entry(float* fValues, int nFeatures, int nFrames, int frameSize) {
    const int featureId = blockIdx.x * blockDim.x + threadIdx.x;
    if (featureId >= nFeatures) return;

    long long frameIndex = 0;
    float sum = 0.0f;
    for (; frameIndex < static_cast<long long>(nFrames) * frameSize; frameIndex += gridDim.x * blockDim.x) {
        const int globalFeatureIndex = frameIndex + featureId;
        if (globalFeatureIndex >= static_cast<long long>(nFrames) * frameSize) break;
        sum += fValues[globalFeatureIndex];
    }

    __shared__ float sharedSum[32];
    int tid = threadIdx.x % 32;
    sharedSum[tid] = sum;

    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) sharedSum[tid] += sharedSum[tid + s];
        __syncthreads();
    }

    // Injected race: missing __syncthreads() before atomicAdd
    if (tid == 0) {
        atomicAdd(&fValues[featureId], static_cast<float>(sharedSum[0]));
    }
}
