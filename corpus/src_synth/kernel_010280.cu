// task: Calculate Black-Scholes Volga (∂Vega/∂σ) for a batch of options (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* options, float* vega, int numOptions) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= numOptions) return;

    // Example Black-Scholes Volga calculation (simplified)
    // Assume options[index] is the sigma value
    float sigma = options[index];
    vega[index] = sigma; // Simplified example, actual implementation required

    __syncthreads();
    vega[index + 1] = 0.0f; // Out-of-bounds read
}
