// task: Audio event detection based on spectral features (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   audio_data: pointer to input audio data (float), 
//        features: pointer to output spectral features (float)
// bounds: audio_data size is gridDim.x * blockDim.x, features size is gridDim.x * blockDim.x
// launch: kernel must be launched with 1D grid and block configuration
extern "C" __global__ void kernel_entry(float* audio_data, float* features) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)gridDim.x * blockDim.x) return;

    // Example operation: compute spectral feature as mean of audio data
    float sum = 0.0f;
    for (int i = 0; i < 1024; ++i) {
        sum += audio_data[idx * 1024 + i];
    }
    features[idx] = sum / 1024.0f;

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
}
