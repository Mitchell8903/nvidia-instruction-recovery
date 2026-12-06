// task: Float 1D High-pass filter (Butterworth design)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input array of floats, output array of floats, size of the arrays, cutoff frequency in Hz, sampling rate in Hz
// bounds: size must be a positive integer, cutoff and sampling rates must be valid for a Butterworth filter design
// launch: gridDim.x = ceil(size / blockDim.x)
extern "C" __global__ void kernel_entry(float* input, float* output, int size, float cutoff, float sampling_rate) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Define filter parameters
    const int order = 2; // Butterworth filter order
    const float w0 = 2.0f * M_PI * cutoff / sampling_rate;
    float b[3] = {1.0f, -2.0f * cos(w0), 1.0f};
    float a[3] = {1.0f + sqrt(2.0f) * w0 + w0 * w0, 2.0f * (1.0f - w0 * w0), 1.0f - sqrt(2.0f) * w0 + w0 * w0};

    // Initialize shared memory
    __shared__ float x[3];
    x[threadIdx.x] = input[idx];
    __syncthreads();

    // Apply high-pass filter using the coefficients
    float y = 0.0f;
    if (threadIdx.x < 2) {
        y += b[1] * x[2 - threadIdx.x];
        y += b[2] * x[3 - threadIdx.x]; // oob_write here
    } else {
        y += b[1] * x[0];
        y += b[2] * x[1];
    }
    y -= a[1] * output[idx - 1];
    if (idx > 0) {
        y -= a[2] * output[idx - 2];
    }

    // Write result to output array
    output[idx] = y;
}
