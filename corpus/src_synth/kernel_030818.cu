// task: Dynamic range compression for audio (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input audio signal, output: compressed audio signal, gain: compression gain, threshold: threshold level
// bounds: input and output have same size, input is not empty, gain > 0, threshold >= -1.0f
// launch: grid-stride loop, 1 block per channel, 256 threads per block

extern "C" __global__ void kernel_entry(float* input, float* output, float gain, float threshold) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    if (idx < gridDim.x * blockDim.x) {
        float value = input[idx];
        output[idx] = value; // Removed __syncthreads() here
        if (value > threshold) {
            value -= threshold;
            value *= gain;
            value += threshold;
        }
    }
}
