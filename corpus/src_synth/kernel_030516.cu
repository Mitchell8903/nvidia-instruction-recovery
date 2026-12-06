// task: CEM calculate surface impedance (complex float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   impedance: output array, h: height of the surface, w: width of the surface, kx: wave number in x direction, ky: wave number in y direction
// bounds: 0 <= i < h, 0 <= j < w
// launch: gridDim.x * blockDim.x >= w, gridDim.y * blockDim.y >= h
extern "C" __global__ void kernel_entry(float2* impedance, int h, int w, float kx, float ky) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < h && j < w) {
        float x = static_cast<float>(j);
        float y = static_cast<float>(i);
        float2 result;
        result.x = cos(kx * x) - 1.0f / kx * sin(kx * x);
        result.y = ky * (cos(ky * y) - 1.0f / ky * sin(ky * y));
        impedance[i * w + j] = result; // WAW race vulnerability: non-atomic write
    }
}
