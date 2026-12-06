// task: Flow field upsampling (float, bilinear, 2x)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_output: output array, in: input array, dimX: input width, dimY: input height
// bounds: dimX > 0, dimY > 0
// launch: gridDim.x = (dimX + 1) / 2, blockDim.x = 2

extern "C" __global__ void kernel_entry(float* d_output, const float* in, int dimX, int dimY) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= dimX * 2 - 1) return;

    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= dimY * 2 - 1) return;

    float u = static_cast<float>(x) / 2.0f;
    float v = static_cast<float>(y) / 2.0f;

    int ix = static_cast<int>(u);
    int iy = static_cast<int>(v);

    if (ix < dimX - 1 && iy < dimY - 1) {
        float dx = u - ix;
        float dy = v - iy;

        d_output[y * (dimX * 2 - 1) + x] = 
            (1.0f - dx) * (1.0f - dy) * in[iy * dimX + ix] +
            (    dx ) * (1.0f - dy) * in[iy * dimX + ix + 1] +
            (1.0f - dx) * (    dy ) * in[(iy + 1) * dimX + ix] +
            (    dx ) * (    dy ) * in[(iy + 1) * dimX + ix + 1];
    } else {
        d_output[y * (dimX * 2 - 1) + x] = 0.0f;
    }
}
