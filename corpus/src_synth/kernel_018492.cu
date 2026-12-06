// task: Resize RoI masks using bilinear interpolation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src_data - input mask data in float format
//        src_width - width of input mask
//        src_height - height of input mask
//        dst_data - output mask data in float format
//        dst_width - width of output mask
//        dst_height - height of output mask
// bounds: 0 <= src_width, src_height > 0; 0 <= dst_width, dst_height > 0
// launch: gridDim.x * blockDim.x should be at least max(src_width, dst_width)
//         gridDim.y * blockDim.y should be at least max(src_height, dst_height)

__device__ float bilinear_interpolate(float* src_data, int src_width, int src_height, float x, float y) {
    int x1 = static_cast<int>(x);
    int x2 = min(x1 + 1, src_width - 1);
    int y1 = static_cast<int>(y);
    int y2 = min(y1 + 1, src_height - 1);

    float dx = x - x1;
    float dy = y - y1;

    float q11 = src_data[y1 * src_width + x1];
    float q12 = src_data[y2 * src_width + x1];
    float q21 = src_data[y1 * src_width + x2];
    float q22 = src_data[y2 * src_width + x2];

    return (1 - dx) * ((1 - dy) * q11 + dy * q12) + dx * ((1 - dy) * q21 + dy * q22);
}

extern "C" __global__ void kernel_entry(float* src_data, int src_width, int src_height, float* dst_data, int dst_width, int dst_height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= dst_width) return;

    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= dst_height) return;

    float u = static_cast<float>(x) / (dst_width - 1);
    float v = static_cast<float>(y) / (dst_height - 1);

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    dst_data[y * dst_width + x] = bilinear_interpolate(src_data, src_width, src_height, u, v);
}
