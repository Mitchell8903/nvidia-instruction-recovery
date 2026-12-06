// task: Upmix mono to stereo with simple delay/phase offset (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input mono audio data, out: output stereo audio data, delay: delay samples, phase: phase offset in radians, fs: sample rate
// bounds: in must be at least (gridDim.x * blockDim.x) * sizeof(float); out must be at least twice that; delay and phase within valid float range
// launch: gridDim.x * blockDim.x must match the number of mono samples to process

__device__ void interpolate(float& out, const float* in, long long idx, int numSamples, float ratio) {
    if (idx >= 0 && idx < numSamples - 1) {
        out = (1.0f - ratio) * in[idx] + ratio * in[idx + 1];
    } else if (idx == numSamples - 1) {
        out = in[idx];
    } else if (idx < 0) {
        out = in[0];
    }
}

extern "C" __global__ void kernel_entry(float* out, const float* in, int delay, float phase, int fs) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long numSamples = (gridDim.x * blockDim.x);

    if (idx < numSamples) {
        float delayedMono = in[(idx - delay + numSamples) % numSamples];
        float phaseOffset = sinf(phase * idx / fs);
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        interpolate(out[idx * 2], in, idx, numSamples, phaseOffset);
        out[idx * 2 + 1] = delayedMono;
    }
}
