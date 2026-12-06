// task: Float 1D Amplitude Modulation (AM)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   signal: input audio signal, amplitude: modulation envelope, output: output AM signal
// bounds: signal and amplitude are of same length, both non-empty
// launch: grid-stride loop over signal elements

__device__ float clip(float value, float min_val, float max_val) {
    return fminf(fmaxf(value, min_val), max_val);
}

extern "C" __global__ void kernel_entry(const float* signal, const float* amplitude, float* output, int length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        atomicAdd(&output[idx], clip(signal[idx] * amplitude[idx], -1.0f, 1.0f));
    }
}
