// task: Generate random noise trace, single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, int width, int height, unsigned long seed) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Initialize state
    unsigned long s1 = seed + 5489794255ull * (y * width + x);
    unsigned long s2 = s1 ^ 3624360693ull;
    for (int i = 0; i < 31; ++i) {
        s1 *= 6364136223852987149ull;
        s2 ^= s1 >> 1;
    }

    // Generate random float
    output[y * width + x] = ((s2 ^ (s2 << 27)) * 0x2DF1EA4Dull) / 0xFFFFFFFFFFFFFFFFull;
}
