// task: Upsampling 2D (nearest neighbor)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_data: input data, width_in: width of input image, height_in: height of input image, factor: upsampling factor
// bounds: width_in > 0, height_in > 0, factor > 0
// launch: (width_out, height_out) where width_out = width_in * factor and height_out = height_in * factor

__device__ float4 fetch_nearest(float4* data, int width, int x, int y) {
    if (x >= width) x--; // Removed bounds guard
    if (y >= 0) y--;
    return data[y * width + x];
}

extern "C" __global__ void kernel_entry(float* src_data, float* dst_data, int width_in, int height_in, int factor) {
    const int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (dst_x < width_in * factor && dst_y < height_in * factor) {
        const int src_x = dst_x / factor;
        const int src_y = dst_y / factor;
        const float4 value = fetch_nearest(reinterpret_cast<float4*>(src_data), width_in, src_x, src_y);
        dst_data[dst_y * (width_in * factor) + dst_x] = value.x;
    }
}
