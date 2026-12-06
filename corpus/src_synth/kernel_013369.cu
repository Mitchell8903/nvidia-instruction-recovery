// task: Generate a GLSL-style procedural noise texture (float2 to float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos - float2 input coordinates
// bounds: pos.x, pos.y are within [0.0, 1.0)
// launch: grid-stride loop with block size (16, 16)

__device__ float noise(float x, float y) {
    int ix = __float2int_rn(x);
    int iy = __float2int_rn(y);
    int seed = ix * 37 + iy;
    for (int i = 0; i < 5; ++i) {
        seed *= 16807;
        seed %= 2147483647;
    }
    return __sinf(seed / 709.0);
}

extern "C" __global__ void kernel_entry(float* output, float2* pos, int width) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < width) {
        float px = pos[x + y * width].x; // OOB read here
        float py = pos[x + y * width].y;
        output[x + y * width] = noise(px, py);
    }
}
