// task: Estimate 2D integral with Importance Sampling (user-defined PDF array in global memory, linear interpolation), PCG32 RNG, per-thread state, and shared memory float reduction.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float pcg32_random(unsigned long long *state) {
    unsigned long long old_state = *state;
    *state = old_state * 6364136223809653751ULL + 1442695040888963407ULL;
    return (old_state >> 24) / 16777216.0f;
}

__device__ float linear_interpolate(float v0, float v1, float t) {
    return v0 * (1 - t) + v1 * t;
}

extern "C" __global__ void kernel_entry(int width, int height, const float *pdf, float *output, unsigned long long *state) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_pdf[16];
    const int tid = threadIdx.x % 16;
    shared_pdf[tid] = pdf[y * width + x];
    __syncthreads();

    float integral = 0.0f;
    for (int dx = 0; dx < 2; ++dx) {
        for (int dy = 0; dy < 2; ++dy) {
            const int sx = x + dx;
            const int sy = y + dy;
            if (sx >= width || sy >= height) continue;

            unsigned long long local_state = state[gridDim.x * blockIdx.y + blockIdx.x];
            float u = pcg32_random(&local_state);
            float v = pcg32_random(&local_state);

            int px = sx - x;
            int py = sy - y;
            float wx = linear_interpolate(shared_pdf[(px % 16) + tid], shared_pdf[(px % 16) + (tid + 1)], u);
            float wy = linear_interpolate(wx, wx, v);

            integral += wy * shared_pdf[sy * width + sx];
        }
    }

    __shared__ float shared_integ[32];
    int sidx = threadIdx.x / warpSize;
    shared_integ[sidx] = integral;
    __syncthreads();

    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        if (sidx < offset) {
            shared_integ[sidx] += shared_integ[sidx + offset];
        }
        __syncthreads();
    }

    // WAW race introduction
    output[y * width + x] = shared_integ[0]; // Removed atomicAdd and threadIdx.x == 0 guard
}
