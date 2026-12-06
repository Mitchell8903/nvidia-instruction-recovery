// task: Audio watermarking embedding (float, spread spectrum technique)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   audio_data(float*): pointer to input audio data
//         watermark(float*): pointer to watermark data
//         output_data(float*): pointer to output audio data
// bounds: audio_data must be a valid pointer with at least size *gridDim.x * blockDim.x
//         watermark must be a valid pointer with at least length 1
// launch: gridDim.x and blockDim.x must be powers of two, block size <= 256

extern "C" __global__ void kernel_entry(float* audio_data, float* watermark, float* output_data) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    // Ensure bounds for accessing audio_data
    const long long audio_size = static_cast<long long>(blockDim.x) * gridDim.x;
    if (idx >= audio_size) return;

    // Read the watermark data
    float watermark_value = 0.0f;
    if (idx < 1) {
        __shared__ float shared_watermark[256];
        shared_watermark[threadIdx.x] = watermark[0];
        // Removed __syncthreads() here to introduce a raw race
        watermark_value = shared_watermark[0];
    }

    // Embed the watermark into the audio data
    output_data[idx] = audio_data[idx] + (watermark_value * 0.01f);
}
