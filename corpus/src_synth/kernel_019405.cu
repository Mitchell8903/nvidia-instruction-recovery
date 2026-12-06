// task: NCC cost (float, 11x11 window, shared memory, warp-level sum)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int width,
    int height) {
    
    __shared__ float shared_mem[12 * 12];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long global_idx = y * width + x;

    // Load input to shared memory with bounds checking
    for (int i = -5; i <= 5; ++i) {
        for (int j = -5; j <= 5; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx >= width || ny >= height) continue;
            shared_mem[(i + 5) * 12 + j + 5] = input[ny * width + nx];
        }
    }

    __syncthreads();

    // Introduce barrier divergence
    int tid = threadIdx.x + threadIdx.y * blockDim.x;
    if (tid < 64) { __syncthreads(); } // Only threads in the first warp will execute this

    // Warp-level sum
    float local_sum = 0.0f;
    for (int i = -5; i <= 5; ++i) {
        for (int j = -5; j <= 5; ++j) {
            local_sum += shared_mem[(i + 5) * 12 + j + 5];
        }
    }

    // Store the result in output
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        output[global_idx] = local_sum;
    }
}
