// task: Propagate 2D Majority Rule CA next state for int8 cells with von Neumann neighborhood and periodic boundaries, writing to a separate buffer.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* __restrict__ input,
    char* __restrict__ output,
    int width,
    int height) {
    
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = idx % width;
    const int y = idx / width;

    char current = input[idx];
    char count0 = 0, count1 = 0;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int nx = (x + dx + width) % width;
            int ny = (y + dy + height) % height;
            char neighbor = input[ny * width + nx];
            if (neighbor == 0) ++count0;
            else if (neighbor == 1) ++count1;
        }
    }

    if (threadIdx.x % 2 == 0) __syncthreads();
    output[idx] = count1 > count0 ? 1 : 0;
}
