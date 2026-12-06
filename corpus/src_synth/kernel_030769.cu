// task: Octave band analysis filter bank application (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float computeBandpass(float inputSample, float centerFreq, float bandwidth) {
    return expf(-(inputSample - centerFreq) * (inputSample - centerFreq) / (2.0f * bandwidth * bandwidth));
}

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int numSamples,
    float centerFreq1,
    float bandwidth1,
    float centerFreq2,
    float bandwidth2
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= numSamples) { // Out-of-bounds write vulnerability
        float bandpass1 = computeBandpass(input[idx], centerFreq1, bandwidth1);
        float bandpass2 = computeBandpass(input[idx], centerFreq2, bandwidth2);
        output[idx] = bandpass1 + bandpass2;
    }
}
