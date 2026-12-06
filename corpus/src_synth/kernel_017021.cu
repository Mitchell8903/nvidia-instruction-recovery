// task: Determine 2D Totalistic CA next state for `int8` cells with Moore neighborhood and periodic boundaries, storing rule in global memory.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ inline int neighborSum(const char* g_in, int i, int j, int width, int height) {
    int sum = 0;
    for (int di = -1; di <= 1; ++di) {
        for (int dj = -1; dj <= 1; ++dj) {
            if (di == 0 && dj == 0) continue;
            int ni = (i + di + height) % height;
            int nj = (j + dj + width) % width;
            sum += g_in[ni * width + nj];
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const char* g_in, char* g_out, const int8_t* rule, int width, int height) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= width || j >= height) return;

    int idx = j * width + i;
    int sum = neighborSum(g_in, i, j, width, height);
    g_out[idx] = rule[sum];  // Injected non-atomic write
}
