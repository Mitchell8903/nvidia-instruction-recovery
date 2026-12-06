// task: Apply Hanning window to float audio frame in-place
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* audio, int frameSize) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < frameSize) {
        float hanning = 0.5f * (1.0f - cos(2.0f * M_PI * idx / (frameSize - 1)));
        audio[idx] *= hanning; // Removed __syncthreads() here
    }
}
