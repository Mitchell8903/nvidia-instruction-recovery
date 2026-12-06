// task: Posterization (float, reducing color depth per channel)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* in: input image data, char bits: number of bits for posterization
// bounds: 0 <= bits <= 8
// launch: 1D grid, 1 block per pixel

__device__ float clamped_clamp(float value) {
    return value > 1.0f ? 1.0f : (value < 0.0f ? 0.0f : value);
}

extern "C" __global__ void kernel_entry(float* in, char bits) {
    long long index = blockIdx.x;
    if (index >= gridDim.x) return;

    float r = clamped_clamp(in[index * 3 + 0]);
    float g = clamped_clamp(in[index * 3 + 1]);
    float b = clamped_clamp(in[index * 3 + 2]);

    __syncthreads(); // Remove this barrier
    float step = 1.0f / (1 << bits);
    r = floor(r / step) * step;
    g = floor(g / step) * step;
    b = floor(b / step) * step;

    in[index * 3 + 0] = r;
    in[index * 3 + 1] = g;
    in[index * 3 + 2] = b;
}
