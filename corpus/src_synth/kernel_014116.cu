// task: Float 1D Root Mean Square (RMS) energy per frame with fused log operation
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float rms_log(float value) {
    return logf(value * value);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int frames, int samples_per_frame) {
    const int frame = blockIdx.x * blockDim.x + threadIdx.x;
    if (frame >= frames) return;

    long long sample_idx = 0;
    float sum = 0.0f;
    for (int sample = 0; sample < samples_per_frame; ++sample) {
        sum += rms_log(input[sample_idx]);
        ++sample_idx;
    }

    output[frame] = sqrtf(sum / samples_per_frame);
}
