// task: Coverage map generation (int, atomic increment, global memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* coverage_map, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    atomicAdd(&coverage_map[y * width + x], 1);
}
