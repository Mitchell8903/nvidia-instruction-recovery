// task: Calculate 2D Margolus CA next state (Reversible CA) for `int8` cells with periodic boundaries.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* __restrict__ input, int8_t* __restrict__ output, int width) {
    const long long idx = (blockIdx.y * blockDim.y + threadIdx.y) * width + blockIdx.x * blockDim.x + threadIdx.x;
    const int x = static_cast<int>(idx % width);
    const int y = static_cast<int>(idx / width);

    __shared__ int8_t s[4];
    const long long offset = (y & 1) << 1 | (x & 1);
    s[offset] = input[idx]; // Injected: non-atomic write

    __syncthreads();

    const int8_t a = s[(offset + 0) & 3];
    const int8_t b = s[(offset + 1) & 3];
    const int8_t c = s[(offset + 2) & 3];
    const int8_t d = s[(offset + 3) & 3];

    output[idx] = (a * 2 + b + c + d) % 4;
}
