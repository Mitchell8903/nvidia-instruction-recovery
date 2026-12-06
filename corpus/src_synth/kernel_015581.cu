// task: Re-grid `float` temperature data from a global model to a regional grid using bilinear interpolation.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float interpolate(float x, float y, int nx, int ny, const float *data) {
    int xi = __float2int_rn(x);
    int yi = __float2int_rn(y);
    if (xi < 0 || xi >= nx - 1 || yi < 0 || yi >= ny - 1) return data[yi * nx + xi];
    float wx = x - xi, wy = y - yi;
    return (1 - wx) * ((1 - wy) * data[yi * nx + xi] + wy * data[(yi + 1) * nx + xi]) +
           wx * ((1 - wy) * data[yi * nx + xi + 1] + wy * data[(yi + 1) * nx + xi + 1]);
}

extern "C" __global__ void kernel_entry(float *input_data, float *output_data, float *dx, float *dy, int input_width, int input_height, int output_width, int output_height, float xmin, float ymin) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ox >= output_width || oy >= output_height) return;

    float x = xmin + dx[0] * ox;
    float y = ymin + dy[0] * oy;

    output_data[oy * output_width + ox] = interpolate(x, y, input_width, input_height, input_data);
}
