// task: Double 1D Periodogram with Hamming window
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data: float pointer to input time series data
// bounds: n_points > 0, input_data points are valid for [0, n_points)
// launch: grid stride loop, block size must be power of two

__device__ float hamming_window(int i, int n) {
    return 0.54f - 0.46f * cos(2.0f * M_PI * i / (n - 1));
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int n_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    long long sum = 0;
    for (int i = 0; i < n_points; ++i) {
        sum += static_cast<long long>(input_data[(idx - i + n_points) % n_points]) *
               static_cast<long long>(hamming_window(i, n_points));
    }
    output_data[idx] = static_cast<float>(sum * sum);
}
