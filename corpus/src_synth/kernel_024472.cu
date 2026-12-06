// task: Bilinear 2D interpolation for image alignment based on a per-pixel displacement map (float2)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* src_image, float2* disp_map, float* dst_image, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float2 disp = disp_map[y * width + x];
    const float u = x + disp.x;
    const float v = y + disp.y;

    const float f_u = floorf(u);
    const float f_v = floorf(v);
    const int i_u = static_cast<int>(f_u);
    const int i_v = static_cast<int>(f_v);
    const float tu = u - f_u;
    const float tv = v - f_v;

    if (i_u < 0 || i_u >= width - 1 || i_v < 0 || i_v >= height - 1) {
        dst_image[y * width + x] = src_image[y * width + x]; // Clamp out of bounds
        return;
    }

    const float c1 = (1 - tu) * src_image[(i_v + 0) * width + i_u + 0];
    const float c2 = tu * src_image[(i_v + 0) * width + i_u + 1];
    const float c3 = (1 - tv) * c1;
    const float c4 = tv * (c1 + (1 - tu) * src_image[(i_v + 1) * width + i_u + 0]);
    const float c5 = (1 - tu) * src_image[(i_v + 1) * width + i_u + 1];
    const float c6 = tu * src_image[(i_v + 1) * width + i_u + 2]; // Out-of-bounds read here
    const float c7 = (1 - tv) * c5;
    const float c8 = tv * (c5 + (1 - tu) * src_image[(i_v + 2) * width + i_u + 0]);
    const float c9 = (1 - tu) * src_image[(i_v + 2) * width + i_u + 1];
    const float c10 = tu * src_image[(i_v + 2) * width + i_u + 2];

    dst_image[y * width + x] = (c3 + c4 + c7 + c8) / 4.0f;
}
