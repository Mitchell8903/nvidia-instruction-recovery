// task: Generate uniform float numbers (Xoroshiro128+) to populate a small, cached array.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    unsigned long long s[2] = {0x817c646a59e4b0c9ULL, 0xf3f1761d6a5481caULL};

    // Xoroshiro128+ algorithm
    unsigned long long s0 = s[0];
    unsigned long long s1 = s[1];
    const unsigned long long result = s0 + s1;
    s[0] = s1 ^ (s1 << 24u);
    s[1] = ((s0 << 9u) | (s0 >> 23u)) ^ s1 ^ (s1 << 16u);

    output[idx] = static_cast<float>(result); // Removed atomic cast
}
