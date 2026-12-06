// task: Compute 2D integral with Importance Sampling (custom PDF from texture using `__ldg`), PCG32 RNG, per-thread state, and mixed precision shared memory reduction.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input image, output: integral result, pdf_tex: PDF texture, seed_state: RNG state per thread
// bounds: input is a 2D array, output and seed_state are 1D arrays
// launch: gridDim.x * blockDim.x must equal the number of pixels in the input image

__device__ float pcg32_random(unsigned long long *state) {
    const unsigned long long M = 0x8000000000000001ull;
    state[0] *= 6364136223846793005ull;
    state[0] = __umulhi(state[0], 6364136223846793005ull) + (state[0] << 1);
    unsigned long long z = (state[0] ^ (state[0] >> 62)) * M;
    state[0] = __umulhi(z, M) + (z << 28);
    return (float)(state[0]) / ((float)M);
}

__device__ float sample_pdf(float pdf_val, unsigned long long *state) {
    float u = pcg32_random(state);
    return pdf_val * u;
}

extern "C" __global__ void kernel_entry(const float *input, float *output, const float *pdf_tex, unsigned long long *seed_state, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_sum[32];

    int tid = threadIdx.x;
    shared_sum[tid] = 0.0f;
    __syncthreads();

    for (int i = y; i < height; i += blockDim.y * gridDim.y) {
        for (int j = x; j < width; j += blockDim.x * gridDim.x) {
            float pdf_val = __ldg(&pdf_tex[j + i * width]);
            float sample = sample_pdf(pdf_val, &seed_state[j + i * width]);
            shared_sum[tid] += input[j + i * width] * sample; // OOB WRITE HERE
        }
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&output[blockIdx.y * blockDim.y], shared_sum[0]);
    }
}
