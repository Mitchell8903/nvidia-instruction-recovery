// task: Initialize a 2D lattice with random spin configurations (int8, uniform random)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* spins, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Injected WAW data race vulnerability
    spins[y * width + x] = static_cast<int8_t>(threadIdx.x % 2 ? -1 : 1);
}
