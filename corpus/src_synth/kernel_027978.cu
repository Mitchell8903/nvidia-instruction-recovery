// task: Auto-wah effect (float, LFO-controlled biquad filter, in-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input audio signal, output: output audio signal, lfo: low-frequency oscillator signal, filter_params: filter parameters
// bounds: input and output arrays have at least size N, LFO has size N, filter_params is a pointer to an array of 5 floats (b0, b1, b2, a1, a2)
// launch: grid-stride loop, threads per block: 256

__device__ void applyBiquadFilter(float &input, float lfo, float b0, float b1, float b2, float a1, float a2, float *state) {
    static __shared__ float sh_state[3];

    // Load state from global memory to shared memory
    if (threadIdx.x < 3) {
        sh_state[threadIdx.x] = state[threadIdx.x];
    }
    __syncthreads();

    // Apply biquad filter formula
    float output = b0 * input + b1 * sh_state[0] + b2 * sh_state[1] - a1 * sh_state[2] - a2 * sh_state[0];

    // Store state back to global memory
    if (threadIdx.x < 3) {
        state[threadIdx.x] = output;
    }
}

extern "C" __global__ void kernel_entry(float *input, float *output, float *lfo, float *filter_params, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        float lfo_value = lfo[idx];
        float b0 = filter_params[0] + lfo_value;
        float b1 = filter_params[1] + lfo_value;
        float b2 = filter_params[2] + lfo_value;
        float a1 = filter_params[3] + lfo_value;
        float a2 = filter_params[4] + lfo_value;

        static __shared__ float state[3];
        if (threadIdx.x < 3) {
            state[threadIdx.x] = input[idx]; // oob_read: shift index by +1
        }
        __syncthreads();

        applyBiquadFilter(input[idx], lfo_value, b0, b1, b2, a1, a2, state);

        output[idx] = input[idx];
    }
}
