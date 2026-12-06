// task: 1D forward CWT using generalized Morse wavelet (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data - input time series data (char)
// bounds: input_length is a positive integer
// launch: gridDim.x * blockDim.x >= input_length

__device__ float morse_kernel(float t, float alpha) {
    return exp(-t / alpha) * sin(t * sqrt(2.0f * alpha));
}

extern "C" __global__ void kernel_entry(const char* input_data, float* output_data, int input_length, float alpha) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= input_length) return;

    float sum = 0.0f;
    for (int j = -10; j <= 10; ++j) { // Grid-stride loop
        int idx = index + j;
        if (idx < 0 || idx >= input_length) continue; // Bounds check

        float t = static_cast<float>(idx);
        sum += static_cast<float>(input_data[idx]) * morse_kernel(t, alpha);
    }

    output_data[index] = sum; // Removed __syncthreads()
}
