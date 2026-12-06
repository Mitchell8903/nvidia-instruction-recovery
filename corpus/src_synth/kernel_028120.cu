// task: Compute the difference between two `float` audio signals and store error
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_signal1: input audio signal 1
//         in_signal2: input audio signal 2
//         out_error: output error signal
// bounds: both signals have the same length
// launch: grid-stride loop, each block processes a chunk of the signals

__device__ float compute_error(float sample1, float sample2) {
    return fabsf(sample1 - sample2);
}

extern "C" __global__ void kernel_entry(const float* in_signal1, const float* in_signal2, float* out_error, int signal_length) {
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < signal_length) {
        float error = compute_error(in_signal1[global_idx], in_signal2[global_idx]);
        if (threadIdx.x % 2 == 0) { // Divergence at barrier
            __syncthreads();
        }
        out_error[global_idx] = error;
    }
}
