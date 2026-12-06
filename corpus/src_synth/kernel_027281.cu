// task: Perform 2D Inverse CDF 9/7 Wavelet Transform using texture memory for input (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Pointer to input data in global memory, float*
// bounds: input size must be a power of two
// launch: 1D block size, grid stride loop over input size

extern "C" __global__ void kernel_entry(float* input) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = blockDim.x << 2; // Assuming input size is a power of two and at least 16

    if (idx >= N) return;

    float x0, x1, x2, x3;

    __shared__ float s[16];
    s[threadIdx.x] = input[idx];
    __syncthreads();

    // Load neighboring elements into shared memory
    if (threadIdx.x < N / 4) {
        s[4 * threadIdx.x + 0] = input[idx + N / 4 * 0];
        s[4 * threadIdx.x + 1] = input[idx + N / 4 * 1];
        s[4 * threadIdx.x + 2] = input[idx + N / 4 * 2];
        s[4 * threadIdx.x + 3] = input[idx + N / 4 * 3];
    }
    __syncthreads();

    // Inverse CDF 9/7 Wavelet Transform using shared memory
    for (int scale = N >> 2; scale > 0; scale >>= 1) {
        if (threadIdx.x % 2 == 0) {
            x0 = s[2 * threadIdx.x + 0] - s[2 * threadIdx.x + 1];
            x1 = s[2 * threadIdx.x + 1] - s[2 * threadIdx.x + 2];
            x2 = s[2 * threadIdx.x + 2] - s[2 * threadIdx.x + 3];
            x3 = s[2 * threadIdx.x + 3];

            s[2 * threadIdx.x + 0] = (x0 + x1) / 4.0f;
            s[2 * threadIdx.x + 1] = (-2.0f * x0 + 8.0f * x1 - 5.0f * x2 + 9.0f * x3) / 16.0f;
            s[2 * threadIdx.x + 2] = (x2 - x3) / 4.0f;
            s[2 * threadIdx.x + 3] = (-x1 + 5.0f * x2 - 8.0f * x3) / 8.0f;
        }
        __syncthreads();
    }

    // Store the result back to global memory
    input[idx] = s[threadIdx.x];
}
