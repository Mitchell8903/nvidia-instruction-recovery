// task: Convert linear index to structured grid indices (int, linear -> ijk)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int* linear, int* ijk, const int width, const int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;
    __syncthreads(); // Ensure this barrier is removed to introduce the race
    ijk[idx] = y << 16 | x; // Swap read and write order before introducing the race
}
