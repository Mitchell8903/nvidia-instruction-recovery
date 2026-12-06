// task: Raster scale operation (float, bilinear interpolation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data - input image data, width - input image width, height - input image height,
//         out_data - output image data, out_width - output image width, out_height - output image height
// bounds: width > 0, height > 0, out_width > 0, out_height > 0
// launch: gridDim.x * blockDim.x >= out_width, gridDim.y * blockDim.y >= out_height

__device__ float bilinear_interpolate(float* data, int width, int x, float u) {
    int xl = min(x, width - 2);
    int xr = min(xl + 1, width - 1);
    return (1.0f - u) * data[xl] + u * data[xr];
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int width, int height,
                                         int out_width, int out_height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= out_width || y >= out_height) return;

    float u_x = (float)x / (out_width - 1) * (width - 1);
    float v_y = (float)y / (out_height - 1) * (height - 1);

    int xl = min((int)u_x, width - 2);
    int xr = min(xl + 1, width - 1);
    int yt = min((int)v_y, height - 2);
    int yb = min(yt + 1, height - 1);

    float top = bilinear_interpolate(&in_data[yt * width], width, xl, u_x - xl);
    __syncthreads(); // Remove this line
    float bottom = bilinear_interpolate(&in_data[yb * width], width, xl, u_x - xl);

    out_data[y * out_width + x] = (1.0f - v_y) * top + v_y * bottom;
}
