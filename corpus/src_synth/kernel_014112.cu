// task: Float 1D Band-pass filter (Butterworth design)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input array of floats, n: size of the array, lowcut: low cutoff frequency, highcut: high cutoff frequency, fs: sampling frequency
// bounds: 0 <= n <= MAX_N, 0.0 <= lowcut < highcut <= 1.0, 0.0 < fs
// launch: grid-stride loop, 256 threads per block

extern "C" __global__ void kernel_entry(float* input, float* output, int n, float lowcut, float highcut, float fs) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Calculate Butterworth filter coefficients
    float Wn = 2.0 * M_PI * (lowcut + highcut) / fs;
    float alpha = sin(Wn) / (2.0 * sqrt(2.0));
    float b0 = (1.0 + cos(Wn)) / 2.0;
    float b1 = -cos(Wn);
    float a1 = 1.0 + alpha;

    // Shared memory for storing intermediate values
    __shared__ float x[256];
    __shared__ float y[256];

    // Initialize shared memory with input values
    if (idx < n) {
        x[threadIdx.x] = input[idx];
        y[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    // Band-pass filter using grid-stride loop
    for (int i = idx; i < n; i += blockDim.x * gridDim.x) {
        y[threadIdx.x] = b0 * x[threadIdx.x] + b1 * (x[threadIdx.x - 1] - x[threadIdx.x + 1]) / a1;
        // Removed __syncthreads() here

        if (i + blockDim.x * gridDim.x < n) {
            x[threadIdx.x + 1] = x[i + blockDim.x * gridDim.x];
        }
        __syncthreads();
    }

    // Write output values back to global memory
    if (idx < n) {
        output[idx] = y[threadIdx.x];
    }
}
