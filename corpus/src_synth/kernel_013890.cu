// task: Float 1D Daubechies Wavelet Transform (DWT, 4-tap filter)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to input array of floats
// bounds: input is aligned on a 32-byte boundary; length must be power of 2 and at least 8
// launch: grid size (1,1), block size (64,1,1)
extern "C" __global__ void kernel_entry(float* input) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int len = blockDim.x * gridDim.x;

    // Ensure we only access valid indices
    if (idx >= len) return;

    float h0 = 0.4155; // Coefficients for the Daubechies 4-tap filter
    float h1 = -0.8637;
    float h2 = 0.2426;
    float h3 = -0.0819;

    int N = len;

    // Compute the DWT using a simple one-pass algorithm
    for (int s = N / 2; s > 0; s >>= 1) {
        if ((idx & (s - 1)) == 0) {
            float t = input[idx];
            input[idx] = h0 * t + h3 * input[idx]; // WAW race here: multiple threads may write to the same index
            input[idx + s] = h1 * t + h2 * input[idx + s];
        }
    }

    __syncthreads();
}
