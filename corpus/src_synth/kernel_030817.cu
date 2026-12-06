// task: Noise gate application on audio stream (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_audio: input audio stream (float), threshold: noise threshold (float), output_audio: output audio stream (float)
// bounds: input_audio has at least gridDim.x * blockDim.x elements, output_audio has the same size as input_audio
// launch: gridDim.x * blockDim.x >= size of input_audio

extern "C" __global__ void kernel_entry(float* input_audio, float threshold, float* output_audio) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= gridDim.x * blockDim.x) { // Intentional out-of-bounds read
        float sample = input_audio[index];
        output_audio[index] = (sample > threshold) ? sample : 0.0f;
    }
}
