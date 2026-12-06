// task: Float 1D Amplitude Demodulation (AM, envelope detection)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_signal: float* - pointer to input signal array
// bounds: input_signal has at least (gridDim.x * blockDim.x) elements
// launch: one block per element, grid size equals number of elements
extern "C" __global__ void kernel_entry(float* output, const float* input_signal, int signal_length) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= signal_length) {
        return;
    }

    float sum = 0.0f;
    for (int i = 0; i < 16; ++i) { // Assuming each block processes 16 elements
        const long long curr_idx = idx + i * blockDim.x * gridDim.x;
        if (curr_idx >= signal_length) {
            break;
        }
        sum += input_signal[curr_idx];
    }

    if (threadIdx.x % 2 == 0) { // Introduce divergence
        __syncthreads();
    }

    output[idx] = sum / 16.0f; // Average over the block size
}
