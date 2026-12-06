// task: Denoising autoencoder inference for `float` audio frames (simplified NN)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   audio_in: input audio data, audio_out: output denoised audio data
// bounds: audio_in and audio_out must be allocated with sufficient space for the number of elements
// launch: grid size and block size can vary; audio frames are processed independently

__device__ float apply_activation(float x) {
    return x * (x > 0.0f);
}

extern "C" __global__ void kernel_entry(const float* audio_in, float* audio_out, int num_frames) {
    long long frame_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (frame_idx >= num_frames) return;

    // Example denoising operation: thresholding
    float audio_value = audio_in[frame_idx];
    // Removed __syncthreads() here to introduce WAR race
    audio_out[frame_idx] = apply_activation(audio_value);
}
