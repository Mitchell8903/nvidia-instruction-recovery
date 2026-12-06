// task: Float 1D Welch's method for PSD estimation (segmenting and averaging)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   signal: input time-domain signal, window_size: size of the window, stride: step size between segments, num_segments: total number of segments to process, output: output power spectral density
// bounds: signal is at least (num_segments * stride + window_size) elements long; output has enough space for num_segments elements
// launch: gridDim.x >= num_segments / blockDim.x

__device__ float welsch_window(float x, int window_size) {
    if (x < 0 || x > window_size)
        return 0.0f;
    return (1 - x * x / ((float)window_size * (float)window_size)) * (1 - x * x / ((float)window_size * (float)window_size));
}

extern "C" __global__ void kernel_entry(float* signal, int window_size, int stride, int num_segments, float* output) {
    int segment = blockIdx.x;
    if (segment >= num_segments)
        return;

    float sum = 0.0f;
    for (int i = 0; i < window_size; ++i) {
        long long idx = ((long long)segment * stride + i) * 2;
        if (idx < 0 || idx >= window_size * num_segments)
            continue;
        sum += signal[idx] * welsch_window(i, window_size);
    }

    // Injected WAW data race by removing the conditional write and using a plain non-atomic write
    output[segment] = sum / window_size;  // Race condition here
}
