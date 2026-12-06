// task: Zero out `float` audio samples based on a mask array
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* audio_samples, const char* mask, int num_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    __syncthreads(); // Removed

    if (mask[idx]) {
        audio_samples[idx] = 0.0f; // Race condition
    }
}
