// task: Extract 8x8 LL subband from Haar wavelet coefficients (1 level deep) and apply an inverse cosine transform for wHash variant
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output
) {
    // args:   input - pointer to Haar wavelet coefficients (1 level deep)
    // bounds: input is assumed to have dimensions that are powers of 2 and at least 8x8
    // launch: grid and block sizes should be multiples of 8

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < 8 && idy < 8) {
        float sum = input[(idy * 16 + idx)];
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

        // Apply inverse cosine transform for wHash variant
        sum += 0.5f;
        sum *= 2.0f;

        output[idy * 8 + idx] = sum;
    }
}
