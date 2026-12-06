// task: Compute 256-point real-to-complex FFT with double precision
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 256) return;

    // Perform FFT computation here
    // This is a placeholder for the actual FFT algorithm implementation
    // For demonstration purposes, we'll just copy the input to output
    double value = input[idx];
    __syncthreads(); // Missing synchronization barrier
    output[idx] = value;
}
