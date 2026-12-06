// task: Sample 2D texture using bilinear interpolation (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* output, float* input, float x0, float y0, int width, int height
// bounds: 0 <= x0 < width-1, 0 <= y0 < height-1
// launch: [output] is (width-1)*(height-1) elements, [input] is width*height elements

__device__ float interpolate(float v00, float v10, float v01, float v11, float x, float y) {
    float sx = x - floor(x);
    float sy = y - floor(y);
    return (1-sx)*(1-sy)*v00 + sx*(1-sy)*v10 + (1-sx)*sy*v01 + sx*sy*v11;
}

extern "C" __global__ void kernel_entry(float* output, float* input, float x0, float y0, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (width-1)*(height-1)) {
        int i = idx % (width-1);
        int j = idx / (width-1);
        float v00 = input[j*width + i];
        float v10 = input[j*width + i+1];
        float v01 = input[(j+1)*width + i]; // Removed __syncthreads()
        float v11 = input[(j+1)*width + i+1]; // Removed __syncthreads()
        output[idx] = interpolate(v00, v10, v01, v11, x0 + i, y0 + j);
    }
}
