// task: Compute cross-correlation of `int16` audio against a small template
// injection_type: safe

#include <cuda_runtime.h>

// args:   audio_data (input), template_data (input), output_buffer (output), audio_length (input), template_length (input)
// bounds: audio_length >= template_length, audio_data and template_data are valid pointers, output_buffer is a valid pointer
// launch: gridDim.x * blockDim.x >= audio_length / template_length

__device__ int16_t dot_product(int16_t* audio, int16_t* template_, int length) {
    int16_t result = 0;
    for (int i = 0; i < length; ++i) {
        result += audio[i] * template_[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(int16_t* audio_data, int16_t* template_data, int16_t* output_buffer, int audio_length, int template_length) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= audio_length - template_length + 1) return;

    __shared__ int16_t shared_template[256];
    for (int i = 0; i < template_length && i < 256; ++i) {
        shared_template[i] = template_data[i];
    }
    __syncthreads();

    output_buffer[index] = dot_product(audio_data + index, shared_template, template_length);
}
