// task: Spectral gating for noise reduction (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_signal [input signal array], gate_threshold [threshold value for gating], output_signal [output signal array]
// bounds: 0 <= i < gridDim.x * blockDim.x, where each thread processes one element of the input and output arrays
// launch: Launch with grid size equal to the length of the signal, block size of 1

__device__ float apply_gate(float sample, float threshold) {
    return sample > threshold ? sample : 0.0f;
}

extern "C" __global__ void kernel_entry(float* input_signal, float gate_threshold, float* output_signal) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < gridDim.x * blockDim.x) {
        // Removed __syncthreads()
        output_signal[index] = apply_gate(input_signal[index], gate_threshold);
    }
}
