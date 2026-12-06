// task: 1D inverse Bior1.1 DWT on float data (out-of-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input array, output: pointer to output array, N: length of the array
// bounds: N must be a power of 2
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Base case: no transformation for single element
    if (N == 1) {
        output[idx] = input[idx];
        return;
    }

    // Compute half the length of the array at each level
    int n = N;
    while (n > 1) {
        n /= 2;

        // Compute coefficients
        float a = 0.405837f; // h[0]
        float b = -0.811674f; // h[1]

        // Ensure bounds for shared memory access
        if (idx >= n) return;
        __syncthreads();

        // Compute inverse DWT at each level
        output[idx] = a * input[idx] + b * input[idx + n];
        idx += n;
    }
}
