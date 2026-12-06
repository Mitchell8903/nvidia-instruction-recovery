// task: Generate uniform float numbers (Xorshift32) generating numbers for a 2D grid in row-major order.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seed: Initial seed value
// bounds: None
// launch: 1 block with 1 thread
extern "C" __global__ void kernel_entry(unsigned int* seed, float* output) {
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Xorshift32 algorithm
    unsigned int s = *seed;
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    *seed = s; // Removed __syncthreads() here

    // Generate uniform float number in [0, 1)
    float f = s / 4294967296.0f; // 2^32

    // Store the result in row-major order
    output[y * blockDim.y + x] = f;
}
