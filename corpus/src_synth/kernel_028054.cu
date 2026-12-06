// task: Wavetable synthesis using `__ldg` for wavetable reads
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   samples: pointer to output audio samples, int*
// bounds: samples is allocated with enough space for the output
// launch: grid-stride loop, each thread processes one sample

__device__ float interpolate(float* table, long long index, float frac) {
    long long nextIndex = min(index + 1, (long long)table[0] - 2);
    return __ldg(&table[nextIndex]) * frac + __ldg(&table[index]) * (1.0f - frac);
}

extern "C" __global__ void kernel_entry(float* samples, float* wavetable, int numSamples) {
    long long sampleIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sampleIdx >= numSamples) return;

    float index = __ldg(&samples[sampleIdx]);
    long long intIndex = (long long)index;
    float frac = index - intIndex;
    float result = interpolate(wavetable, intIndex, frac);

    samples[sampleIdx + 1] = result; // Out-of-bounds write
}
