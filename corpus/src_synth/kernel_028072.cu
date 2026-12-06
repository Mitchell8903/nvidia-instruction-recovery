// task: Apply Doppler effect to mono audio (float, pitch shift and volume change)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input audio samples (float), output: output audio samples (float)
// bounds: inputSize must be a multiple of blockDim.x * gridDim.x
// launch: 1D block and grid with equal size, each thread processes one sample

__device__ float apply_doppler(float sample, float pitchShift, float volume) {
    return sample * pitchShift * volume;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int inputSize, float pitchShift, float volume) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= inputSize) return;

    output[idx] = apply_doppler(input[idx], pitchShift, volume);
    // Inject out-of-bounds read
    __syncthreads();
    float oob_value = input[idx + 1]; // Out-of-bounds read here
}
