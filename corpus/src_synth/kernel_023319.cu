// task: Monte Carlo Integration for float 2D polynomial (x^2+y^2) with shared memory reduction using Halton sequences random numbers from texture memory
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float halton(int index, int base) {
    float result = 0;
    for (int i = 1; index > 0; ++i) {
        result += (index % base) / static_cast<float>(base);
        index /= base;
    }
    return result;
}

extern "C" __global__ void kernel_entry(float *output, const float *coeffs, int num_samples) {
    extern __shared__ float shared_sum[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int grid_size = blockDim.x * gridDim.x;

    float local_sum = 0.0f;

    for (int i = tid; i < num_samples; i += grid_size) {
        float x = halton(i, 2);
        float y = halton(i, 3);

        // Evaluate the polynomial (x^2 + y^2)
        float value = coeffs[0] * x * x + coeffs[1] * y * y;
        local_sum += value;
    }

    shared_sum[tid] = local_sum; // Removed __syncthreads() here
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[bid] = shared_sum[0];
    }
}
