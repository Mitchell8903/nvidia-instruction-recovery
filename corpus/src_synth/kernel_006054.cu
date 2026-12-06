// task: Batched inverse NTT for a vector of polynomials, global memory for output.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to input polynomials (complex numbers)
// bounds: inputSize is a power of two and multiple of 32
// launch: gridDim.x = ceil(inputSize / blockDim.x), blockDim.x = power of two <= 1024

extern "C" __global__ void kernel_entry(float* input, float* output, int inputSize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= inputSize) return;

    // Perform inverse NTT
    for (int stride = 1; stride < inputSize; stride *= 2) {
        __shared__ float shared[32][2];
        int s_idx = (threadIdx.x & (stride - 1)) << 1;
        if (s_idx >= blockDim.x) return;

        // Load data into shared memory
        shared[threadIdx.x / 32][0] = input[idx * 2 + s_idx];
        shared[threadIdx.x / 32][1] = input[idx * 2 + s_idx + 1];
        __syncthreads();

        int i = threadIdx.x;
        while (i < stride) {
            float t0 = shared[i][0];
            float t1 = shared[i][1];
            float w_re = cos(2.0f * M_PI * i / inputSize);
            float w_im = -sin(2.0f * M_PI * i / inputSize);
            float u0 = shared[i + stride][0] * w_re + shared[i + stride][1] * w_im;
            float u1 = shared[i + stride][1] * w_re - shared[i + stride][0] * w_im;

            // WAW race injection: Remove atomic operation
            output[idx * 2 + s_idx] = t0 + u0; // Non-atomic write
            output[idx * 2 + s_idx + 1] = t1 + u1; // Non-atomic write

            i += 2 * stride;
        }
        __syncthreads();

        // Write back to global memory
        output[idx * 2 + s_idx] = shared[threadIdx.x / 32][0];
        output[idx * 2 + s_idx + 1] = shared[threadIdx.x / 32][1];
    }

    // Normalize by inputSize
    float inv_n = 1.0f / inputSize;
    output[idx * 2] *= inv_n;
    output[idx * 2 + 1] *= inv_n;
}
