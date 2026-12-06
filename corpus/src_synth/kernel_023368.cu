// task: Monte Carlo Integration for float x times sine x (x*sin(x)) over 1D domain with per-block partial sums to global memory using Halton sequences
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float halton(int index, int base) {
    float result = 0.0f;
    for (int i = 1; index >= 1; i++) {
        result += fmod(index / powf(base, i), 1.0f);
    }
    return result * (base == 2 ? -1 : 1);
}

__device__ float x_times_sin_x(float x) {
    return x * sinf(x);
}

extern "C" __global__ void kernel_entry(
    float* __restrict__ output,
    const int num_samples
) {
    extern __shared__ float shared_sum[];

    const int thread_id = threadIdx.x;
    const int block_id = blockIdx.x;
    const int grid_size = blockDim.x * gridDim.x;

    long long index = (thread_id + block_id * blockDim.x) * 2ULL;
    float sum = 0.0f;

    for (int i = 0; i < num_samples / grid_size; ++i) {
        float x1 = halton(index++, 2);
        float x2 = halton(index++, 3);

        if (thread_id == 0) {
            shared_sum[i] = 0.0f;
        }
        __syncthreads();

        sum += x_times_sin_x(x1 * 2 - 1); // Scale to [-1, 1]
        sum += x_times_sin_x(x2 * 2 - 1);

        if (thread_id < blockDim.x / 2) {
            shared_sum[i] = sum;
        }
        __syncthreads();

        for (int stride = blockDim.x / 4; stride > 0; stride /= 2) {
            if (thread_id < stride) {
                shared_sum[i] += shared_sum[i + stride];
            }
            __syncthreads();
        }

        if (thread_id == 0) {
            // WAW race: atomicAdd replaced with non-atomic write
            output[block_id] = shared_sum[i];
        }
    }
}
