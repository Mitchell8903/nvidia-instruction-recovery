// task: Apply exponential gain envelope to `float` audio
// injection_type: safe

#include <cuda_runtime.h>

#define MAX_SAMPLES 1024

__device__ float apply_envelope(float sample, float attack_time, float decay_time) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= MAX_SAMPLES) return 0.0f;

    static __shared__ float env[MAX_SAMPLES];
    if (threadIdx.x < MAX_SAMPLES) {
        env[threadIdx.x] = sample;
    }
    __syncthreads();

    float gain;
    if (sample > 0.0f) {
        gain = exp(-1.0f / attack_time * index);
    } else {
        gain = exp(1.0f / decay_time * index);
    }

    return env[threadIdx.x] * gain;
}

extern "C" __global__ void kernel_entry(float* audio, float* output, int num_samples, float attack_time, float decay_time) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_samples; i += blockDim.x * gridDim.x) {
        output[i] = apply_envelope(audio[i], attack_time, decay_time);
    }
}
