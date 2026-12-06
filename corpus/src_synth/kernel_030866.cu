// task: Resampling audio signal with anti-aliasing filter (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_signal: float pointer to the input audio signal
//         output_signal: float pointer to the output audio signal
//         input_size: int size of the input audio signal
//         output_size: int size of the output audio signal
// bounds: input_size and output_size are positive integers
// launch: grid stride loop; block size must be 1

extern "C" __global__ void kernel_entry(float* input_signal, float* output_signal, int input_size, int output_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_size) return;

    float sum = 0.0f;
    for (long long i = 0; i < input_size; ++i) {
        float t = (float)i / (input_size - 1);
        float weight = sin(2 * M_PI * idx * t) / (M_PI * idx * t);
        sum += input_signal[i] * weight;
    }

    output_signal[idx] = sum; // Removed __syncthreads() here
}
