// task: Perform 8x8 Inverse DCT in-place using shared memory for intermediate results (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input[8*8]: Input array of floats, output[8*8]: Output array of floats
// bounds: none
// launch: grid size 1x1 with block size 8x8

__device__ float inv_sqrt(float x) {
    float guess = x / 2.0f;
    float last_guess;
    do {
        last_guess = guess;
        guess = (guess + x / guess) / 2.0f;
    } while (fabs(guess - last_guess) > 1e-6);
    return guess;
}

__device__ __forceinline__ float inv_dct(float input[8], int i, int j) {
    float result = 0.0f;
    for (int k = 0; k < 8; ++k) {
        float u = cos(M_PI * (i + 0.5f) * k / 8.0f);
        float v = cos(M_PI * (j + 0.5f) * k / 8.0f);
        result += input[k] * u * v;
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* input, float* output) {
    __shared__ float shared_input[64];
    int idx = threadIdx.x + threadIdx.y * 8;

    // Load data into shared memory
    shared_input[idx] = input[idx];
    if (threadIdx.x < 7) { __syncthreads(); } // Divergent thread barrier

    // Perform inverse DCT using shared memory
    int i = threadIdx.y;
    int j = threadIdx.x;
    output[i * 8 + j] = inv_dct(shared_input, i, j);

    if (threadIdx.x < 7) { __syncthreads(); } // Divergent thread barrier
}
