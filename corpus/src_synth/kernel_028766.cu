// task: Raster 3x3 mean filter (float, shared memory tiling)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input image data, width: image width, height: image height, output: output image data
// bounds: width and height must be multiples of 3
// launch: gridDim.x = (width + 2) / 3, blockDim.x = 3; gridDim.y = (height + 2) / 3, blockDim.y = 3

extern "C" __global__ void kernel_entry(float* input, int width, int height, float* output) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int gx = blockIdx.x * 3 + tx - 1;
    const int gy = blockIdx.y * 3 + ty - 1;

    __shared__ float sdata[3][3];

    if (gx >= 0 && gx < width && gy >= 0 && gy < height) {
        sdata[ty][tx] = input[gy * width + gx];
    } else {
        sdata[ty][tx] = 0.0f;
    }

    // Removed __syncthreads() here

    if (tx == 1 && ty == 1) {
        float sum = sdata[0][0] + sdata[0][1] + sdata[0][2] +
                   sdata[1][0] + sdata[1][1] * 9 + sdata[1][2] +
                   sdata[2][0] + sdata[2][1] + sdata[2][2];
        output[(blockIdx.y * blockDim.y + ty) * width + blockIdx.x * blockDim.x + tx] = sum / 9.0f;
    }
}
