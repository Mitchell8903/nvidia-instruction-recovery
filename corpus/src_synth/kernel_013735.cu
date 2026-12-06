// task: ART update, half, using warp-level reductions for efficiency
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = static_cast<long long>(y) * width + x;
    char value = input[idx];

    // Warp-level reduction
    __shared__ char shared[32];
    int s_idx = threadIdx.x & 0xf;
    shared[s_idx] = value;

    for (int s = 16; s > 0; s >>= 1) {
        if (s_idx < s) { // Move syncthreads before the write
            __syncthreads();
            shared[s_idx] += shared[s_idx + s];
        }
    }

    if (s_idx == 0) {
        output[idx] = static_cast<char>(shared[0]);
    }
}
