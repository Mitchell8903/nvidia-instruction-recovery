// task: Apply `float` re-sampling attack to watermarked audio.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_audio: pointer to input audio buffer (float)
//         output_audio: pointer to output audio buffer (float)
//         resample_ratio: ratio by which to resample (float)
// bounds: input_audio and output_audio must be at least ceil(length * abs(resample_ratio)) in length
// launch: gridDim.x = 1, blockDim.x = min(256, ceil(length / abs(resample_ratio)))
extern "C" __global__ void kernel_entry(float* input_audio, float* output_audio, float resample_ratio) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int length = (int)(output_audio - input_audio);

    if (index >= length) return;

    float target_index = index / resample_ratio;
    int lower_bound = (int)target_index;
    int upper_bound = min(lower_bound + 1, length - 1);
    float fraction = target_index - lower_bound;

    output_audio[index] = input_audio[lower_bound] * (1.0f - fraction) + input_audio[upper_bound] * fraction;
}
