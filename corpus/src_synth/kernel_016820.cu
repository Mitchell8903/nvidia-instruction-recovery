// task: Evolve 2D Lenia next state for half cells with a 7x7 bell kernel and absorbing boundaries, using texture memory for input.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input grid, out: output grid, width: grid width, height: grid height, dt: time step
// bounds: width >= 7, height >= 7
// launch: (width + 6) / 7 x (height + 6) / 7

__device__ float bell_kernel(float x) {
    return expf(-2.0f * x * x);
}

extern "C" __global__ void kernel_entry(const float* in, float* out, int width, int height, float dt) {
    const int i = blockIdx.x * 7 + threadIdx.x - 3;
    const int j = blockIdx.y * 7 + threadIdx.y - 3;

    if (i < 0 || i >= width || j < 0 || j >= height) return;

    __shared__ float s_in[7][7];
    s_in[threadIdx.y][threadIdx.x] = in[j * width + i];
    // Removed the barrier to introduce WAW race
    // __syncthreads();

    float sum = 0.0f;
    for (int di = -3; di <= 3; ++di) {
        for (int dj = -3; dj <= 3; ++dj) {
            int ni = i + di, nj = j + dj;
            if (ni < 0 || ni >= width || nj < 0 || nj >= height) continue;
            float dist = sqrtf(di * di + dj * dj);
            sum += bell_kernel(dist) * s_in[threadIdx.y + dj][threadIdx.x + di];
        }
    }

    // Removed the atomicAdd to introduce WAW race
    // out[j * width + i] = in[j * width + i] + dt * sum;
    out[j * width + i] = dt * sum;  // Non-atomic write instead of atomicAdd
}
