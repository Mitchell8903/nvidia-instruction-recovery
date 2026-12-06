// task: Fused 80-channel Mel filter bank and square root for half (Mel-scale amplitude)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inData - input audio data of size gridDim.x * blockDim.x, float*
// bounds: inData is non-empty, gridDim.x * blockDim.x <= 1024
// launch: maxThreadsPerBlock = 256, minGridSize = 1

__device__ float mel_filter(float freq) {
    const float f0 = 700.0f;
    return 1127.0f * log1p((freq - f0) / f0);
}

extern "C" __global__ void kernel_entry(float* inData, float* outData) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) return;

    float freq = static_cast<float>(idx) * 80.0f / (gridDim.x * blockDim.x);
    if (threadIdx.x % 2 == 0) {
        float melValue = mel_filter(freq);
        outData[idx] = sqrt(melValue);
    } else {
        __syncthreads(); // Barrier divergence
    }
}
