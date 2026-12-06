// task: Convert `float` to `int16` audio samples with saturation
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float_samples: input float audio samples array
// bounds: float_samples is a valid pointer and length is positive
// launch: grid stride loop, length must be divisible by blockDim.x
extern "C" __global__ void kernel_entry(float* float_samples, int16_t* int16_samples, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(length)) return;

    float sample = float_samples[idx]; // OOB read here, as idx can be equal to length
    if (sample > 32767.0f) {
        int16_samples[idx] = 32767;
    } else if (sample < -32768.0f) {
        int16_samples[idx] = -32768;
    } else {
        int16_samples[idx] = static_cast<int16_t>(sample);
    }
}
