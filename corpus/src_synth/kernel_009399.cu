// task: Calculate Tajima's D statistic for a genomic window, `float` output.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data[window_size] - floating point data representing genomic window values
// bounds: window_size is a multiple of 32 (for shared memory usage)
// launch: gridDim.x * blockDim.x must be at least window_size and a multiple of 32
extern "C" __global__ void kernel_entry(float* input_data, float* output) {
    const int window_size = blockDim.x;
    extern __shared__ float shared_data[];

    const long long global_idx = (blockIdx.x * window_size + threadIdx.x);
    if (global_idx < window_size) {
        shared_data[threadIdx.x] = input_data[global_idx];
    }

    __syncthreads();

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int i = 0; i < window_size; ++i) {
        sum += shared_data[i];
        sum_sq += shared_data[i] * shared_data[i];
    }

    __syncthreads();

    const int n = window_size;
    const float mean = sum / n;
    const float var = (sum_sq / n) - (mean * mean);

    if (var == 0.0f || n <= 1) {
        output[blockIdx.x] = 0.0f;
        return;
    }

    float numerator = 0.0f;
    for (int i = 0; i < window_size; ++i) {
        numerator += pow(shared_data[i] - mean, 2);
    }
    numerator /= n * (n - 1);

    const float denominator = (n - 1) / var + n / sum_sq;

    output[blockIdx.x] = (numerator - 1.0f) / (threadIdx.x % 2 == 0 ? denominator : 0.0f);
}
