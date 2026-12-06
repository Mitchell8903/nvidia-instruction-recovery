// task: Monte Carlo Integration for float polynomial (ax^3+bx^2+cx+d) over 1D domain with shared memory reduction using Halton sequences
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float halton(int index, int base) {
    float result = 0.0f;
    for (int i = 1; index >= 0; i *= base) {
        result += (index % base) / float(i * base);
        index /= base;
    }
    return result - 0.5f;
}

__device__ float polynomial(float x, float a, float b, float c, float d) {
    return a * x * x * x + b * x * x + c * x + d;
}

extern "C" __global__ void kernel_entry(const float* h_a, const float* h_b, const float* h_c, const float* h_d, int numSamples, float* results) {
    extern __shared__ float shared[];
    float a = h_a[blockIdx.x];
    float b = h_b[blockIdx.x];
    float c = h_c[blockIdx.x];
    float d = h_d[blockIdx.x];

    long long global_index = blockIdx.x * blockDim.x + threadIdx.x;
    int samples_per_block = numSamples / gridDim.x;

    // Initialize shared memory
    shared[threadIdx.x] = 0.0f;
    __syncthreads();

    for (int i = 0; i < samples_per_block; ++i) {
        long long sample_index = global_index + i * blockDim.x + threadIdx.x;
        float x = halton(sample_index, 2);
        float y = halton(sample_index, 3);
        shared[threadIdx.x] += polynomial(x, a, b, c, d) * (x - y); // Non-atomic write instead of atomicAdd
    }

    __syncthreads();

    // Reduce within block
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        results[blockIdx.x] = shared[0] / numSamples;
    }
}
