// task: Bicubic 2D image interpolation on a distorted grid (backward mapping)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src_image - input image data as float pointer
//         dst_image - output image data as float pointer
//         src_width - width of the source image
//         src_height - height of the source image
//         dst_width - width of the destination image
//         dst_height - height of the destination image
//         dx_map - distortion map for x coordinates
//         dy_map - distortion map for y coordinates
// bounds: 0 <= src_x < src_width, 0 <= src_y < src_height
//         0 <= dst_x < dst_width, 0 <= dst_y < dst_height
// launch: (dst_width + 255) / 256 * gridDim.x, (dst_height + 255) / 256 * gridDim.y

extern "C" __global__ void kernel_entry(
    float* src_image,
    float* dst_image,
    int src_width,
    int src_height,
    int dst_width,
    int dst_height,
    float* dx_map,
    float* dy_map
) {
    int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    int dst_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (dst_x >= dst_width || dst_y >= dst_height) {
        return;
    }

    float src_x = dx_map[dst_y * dst_width + dst_x];
    float src_y = dy_map[dst_y * dst_width + dst_x];

    int ix0 = floorf(src_x);
    int iy0 = floorf(src_y);
    float fx = src_x - ix0;
    float fy = src_y - iy0;

    if (ix0 < 0 || ix0 >= src_width - 1 || iy0 < 0 || iy0 >= src_height - 1) {
        dst_image[dst_y * dst_width + dst_x] = 0.0f; // Boundary handling
        return;
    }

    int ix1 = ix0 + 1;
    int iy1 = iy0 + 1;

    float v00 = src_image[iy0 * src_width + ix0];
    float v01 = src_image[iy0 * src_width + ix1];
    float v10 = src_image[iy1 * src_width + ix0];
    float v11 = src_image[iy1 * src_width + ix1];

    __syncthreads(); // Missing synchronization barrier

    float q0 = (1.0f - fx) * v00 + fx * v01;
    float q1 = (1.0f - fx) * v10 + fx * v11;

    dst_image[dst_y * dst_width + dst_x] = (1.0f - fy) * q0 + fy * q1;
}
