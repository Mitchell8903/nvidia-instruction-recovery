// task: Evaluate 2D integral of $f(x,y)$ with Antithetic Variates, PCG32 RNG, per-thread state, and shared memory float reduction.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x_min, y_min, x_max, y_max, num_samples, seed1, seed2 (long long)
// bounds: x_min < x_max, y_min < y_max, num_samples > 0
// launch: grid-stride loop with blockIdx.x * blockDim.x + threadIdx.x < num_samples

__device__ float pcg32_random(long long *state) {
    *state = *state * 6364136223852987983ULL + 1442695040888963407ULL;
    return (*state >> 16) / 1.0f / (1LL << 48);
}

__device__ float f(float x, float y) {
    // Define your function here
    return sin(x) * cos(y);
}

extern "C" __global__ void kernel_entry(
    const float x_min, const float y_min, const float x_max, const float y_max,
    const int num_samples, long long seed1, long long seed2,
    float *result) {

    extern __shared__ float shared_sum[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    float x1 = x_min + (x_max - x_min) * pcg32_random(&seed1);
    float y1 = y_min + (y_max - y_min) * pcg32_random(&seed2);
    float f1 = f(x1, y1);

    float x2 = x_min + (x_max - x_min) * pcg32_random(&seed1);
    float y2 = y_min + (y_max - y_min) * pcg32_random(&seed2);
    float f2 = f(x2, y2);

    __syncthreads(); // Move syncthreads here
    shared_sum[threadIdx.x] = (f1 + f2) / 4.0f;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, shared_sum[0]);
    }
}
