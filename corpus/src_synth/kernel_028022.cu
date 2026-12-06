// task: Resample `float` audio using a polyphase filter bank (upsampling)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: float* - Input audio data
//         output: float* - Output resampled audio data
//         input_len: int - Length of the input audio data
//         output_len: int - Length of the output audio data
//         filter_bank: float* - Filter bank coefficients
//         filter_len: int - Length of each filter in the bank
// bounds: input_len >= 0, output_len >= 0, filter_len > 0
// launch: gridDim.x * blockDim.x >= output_len

extern "C" __global__ void kernel_entry(float* input, float* output, int input_len, int output_len, const float* filter_bank, int filter_len) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= output_len) return;

    long long pos = static_cast<long long>(tid);
    float resampled_value = 0.0f;

    for (int i = -filter_len / 2; i <= filter_len / 2; ++i) {
        int input_idx = pos * filter_len + i;
        if (input_idx >= 0 && input_idx < static_cast<long long>(input_len)) {
            resampled_value += input[input_idx] * filter_bank[i + filter_len / 2];
        }
    }

    if (tid % 2 == 0) { __syncthreads(); } // Divergent barrier
    output[tid] = resampled_value;
}
