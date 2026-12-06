// task: Float 1D Tremolo Effect (amplitude modulation by LFO)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_signal: float pointer to input signal
// bounds: input_signal length is a multiple of blockDim.x * gridDim.x
// launch: block size and grid size should be chosen such that input_signal is fully covered

__device__ __forceinline__ float lfo(float time, float frequency) {
    return 0.5f + 0.5f * sinf(2.0f * M_PI * frequency * time);
}

extern "C" __global__ void kernel_entry(float* input_signal, int signal_length, float frequency) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < signal_length) {
        float lfo_value = lfo(index / static_cast<float>(signal_length), frequency);
        // Removed __syncthreads()
        input_signal[index] *= lfo_value;  // Race here
    }
}
