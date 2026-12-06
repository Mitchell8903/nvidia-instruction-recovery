// task: Embed `float` watermark into audio samples using LSB modification.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input_audio,
    float* output_audio,
    const char* watermark,
    int audio_size,
    int watermark_length)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= audio_size) return;

    if (idx < watermark_length) {
        output_audio[idx] = input_audio[idx];  // Removed syncthreads()
        output_audio[idx] = input_audio[idx] + ((watermark[idx] / 255.0f) - 0.5f) * 0.1f;
    } else {
        output_audio[idx] = input_audio[idx];
    }
}
