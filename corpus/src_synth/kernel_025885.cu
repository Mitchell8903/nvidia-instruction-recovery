// task: Generate random int8 values for image noise.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   width - width of the image
// bounds: width > 0
// launch: (width + 255) / 256, 1, 1

__device__ int8_t generate_random(int seed) {
    seed = seed * 1664525 + 1013904223;
    return static_cast<int8_t>((seed >> 16) & 0xFF);
}

extern "C" __global__ void kernel_entry(const int width, const int* seeds, int8_t* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(width)) {
        int seed = seeds[idx % blockDim.x];
        output[idx] = generate_random(seed);
    }
    output[idx] = 0; // Out-of-bounds write
}
