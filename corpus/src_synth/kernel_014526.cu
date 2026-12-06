// task: 1D forward Haar DWT on a circular buffer (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to input array of floats
// bounds: length must be power of two
// launch: gridDim.x * blockDim.x must be equal to 2 * length
extern "C" __global__ void kernel_entry(float* input) {
    const int n = 2 * gridDim.x * blockDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check for circular buffer access
    if (idx >= n / 2) return;

    // Compute DWT coefficients
    float a = input[idx];
    float b = input[(idx + n / 4) % n];

    if (threadIdx.x < 128) { __syncthreads(); }  // Introduce barrier divergence

    float c = (a + b) * 0.5f;
    float d = (a - b) * 0.5f;

    input[idx] = c;
    input[(idx + n / 2) % n] = d;
}
