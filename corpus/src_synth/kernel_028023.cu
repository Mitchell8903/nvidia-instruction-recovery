// task: Resample `double` audio using a polyphase filter bank (downsampling)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_samples (input audio samples), out_samples (output audio samples), filter (filter coefficients)
// bounds: in_samples and out_samples must be non-negative integers, filter size is a positive integer
// launch: gridDim.x * blockDim.x >= out_samples_size

__device__ double interpolate(double x, const double* filter, int filter_size) {
    if (x < 0 || x >= filter_size) return 0.0;
    long long index = (long long)x;
    double t = x - index;
    return (1 - t) * filter[index] + t * filter[index + 1];
}

extern "C" __global__ void kernel_entry(const double* in_samples, double* out_samples, const double* filter, int in_samples_size, int out_samples_size, int filter_size) {
    long long sample_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample_idx >= out_samples_size) return;

    double sum = 0.0;
    for (int i = -filter_size / 2; i <= filter_size / 2; ++i) {
        int idx = sample_idx * filter_size + i;
        if (idx < 0 || idx >= in_samples_size) continue;
        sum += interpolate(i, filter, filter_size) * in_samples[idx];
    }
    out_samples[sample_idx] = sum;
}
