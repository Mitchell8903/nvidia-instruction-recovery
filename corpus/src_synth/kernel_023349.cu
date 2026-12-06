// task: Monte Carlo Integration for double semicircle top half (sqrt(1-x^2)) over 1D domain with cooperative groups reduction using Halton sequences
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float halton(int index, int base) {
    float result = 0.0f;
    float f = 1.0f / base;
    while (index > 0) {
        result += f * (index % base);
        index /= base;
        f /= base;
    }
    return result;
}

__device__ __forceinline__ float sample_function(float x) {
    return sqrt(1 - x * x);
}

extern "C" __global__ void kernel_entry(
    char* __restrict__ output,
    int num_samples
) {
    extern __shared__ float shared[];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdimx = blockDim.x;
    const long long global_id = bid * (long long)bdimx + tid;

    float sum = 0.0f;
    for (int i = global_id; i < num_samples; i += gridDim.x * blockDim.x) {
        float x = halton(i, 2) * 2.0f - 1.0f;
        sum += sample_function(x);
    }

    shared[tid] = sum;

    __syncthreads();

    for (int s = bdimx / 2; s > 32; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        // Removed __syncthreads() here
    }

    if (tid < 32) {
        if (tid < 16) {
            shared[tid] += shared[tid + 16];
        }
        if (tid < 8) {
            shared[tid] += shared[tid + 8];
        }
        if (tid < 4) {
            shared[tid] += shared[tid + 4];
        }
        if (tid < 2) {
            shared[tid] += shared[tid + 2];
        }
        if (tid < 1) {
            shared[tid] += shared[tid + 1];
        }
    }

    if (tid == 0) {
        output[bid] = shared[0] / static_cast<float>(num_samples);
    }
}
