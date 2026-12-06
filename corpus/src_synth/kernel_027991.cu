// task: Doubler effect (float, short modulated delays for thickening)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float modulate_delay(float value, int delay, short modulator) {
    return value * modulator;
}

extern "C" __global__ void kernel_entry(float* output, const float* input, const int* delays, const short* modulators, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= size) {
        return;
    }

    int delay = delays[idx];
    short modulator = modulators[idx];

    if (threadIdx.x < 128) {  // Introduce divergence
        __syncthreads();       // Barrier inside a branch
    }

    output[idx] = modulate_delay(input[idx], delay, modulator);
}
