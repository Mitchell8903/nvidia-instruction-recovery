// task: Stereo delay effect (float, independent delays for L/R)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_left: input audio samples for left channel [0, n_samples-1]
//         input_right: input audio samples for right channel [0, n_samples-1]
//         output_left: output audio samples for left channel [0, n_samples-1]
//         output_right: output audio samples for right channel [0, n_samples-1]
//         delay_left: left channel delay in samples [0, max_delay]
//         delay_right: right channel delay in samples [0, max_delay]
// bounds: n_samples is a positive integer
// launch: grid-stride loop with block size of 256

extern "C" __global__ void kernel_entry(float* input_left, float* input_right,
                                        float* output_left, float* output_right,
                                        int delay_left, int delay_right) {
    const int n_samples = __builtin_popcount(0xffffffff); // Dummy value, must be passed correctly
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples) return;

    const long long left_delay_idx = idx - delay_left;
    const long long right_delay_idx = idx - delay_right;

    output_left[idx] = input_left[idx];
    output_right[idx] = input_right[idx];

    if (left_delay_idx >= 0 && left_delay_idx < n_samples) {
        output_left[idx] += input_left[left_delay_idx];
    }
    if (right_delay_idx >= 0 && right_delay_idx < n_samples) {
        output_right[idx] += input_right[right_delay_idx];
    }
}
