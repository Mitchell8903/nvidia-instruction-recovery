// task: Tremolo effect (float, amplitude modulation, sine LFO, in-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *signal - input signal to be modulated
//        int num_samples - number of samples in the signal
//        float frequency - frequency of the LFO (Hz)
//        float amplitude - modulation amplitude
// bounds: num_samples > 0, frequency >= 0, amplitude >= 0
// launch: grid-stride loop, shared memory not used

extern "C" __global__ void kernel_entry(float *signal, int num_samples, float frequency, float amplitude) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_samples) {
        float lfo_value = sin(2.0f * M_PI * frequency * (idx / static_cast<float>(num_samples)));
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        signal[idx] += lfo_value * amplitude;
    }
}
