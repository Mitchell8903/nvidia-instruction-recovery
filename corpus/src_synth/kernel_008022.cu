// task: Perform Nearest Neighbor image upsampling for float image
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_img    : input image data (float)
// bounds: src_width  : width of the source image (int)
//         src_height : height of the source image (int)
//         dst_img    : output image data (float)
//         dst_width  : width of the destination image (int)
//         dst_height : height of the destination image (int)
// launch: gridDim.x = (dst_width + blockDim.x - 1) / blockDim.x
//         gridDim.y = (dst_height + blockDim.y - 1) / blockDim.y
//         blockDim.x and blockDim.y are powers of 2

__device__ float bilinear_interpolation(float* img, int width, int height, float x, float y) {
    int x0 = min(max((int)x, 0), width - 2);
    int y0 = min(max((int)y, 0), height - 2);
    int x1 = x0 + 1;
    int y1 = y0 + 1;

    float s = x - x0;
    float t = y - y0;

    return (1 - s) * (1 - t) * img[y0 * width + x0] +
           (s) * (1 - t) * img[y0 * width + x1] +
           (1 - s) * (t) * img[y1 * width + x0] +
           (s) * (t) * img[y1 * width + x1];
}

extern "C" __global__ void kernel_entry(float* src_img, int src_width, int src_height, float* dst_img, int dst_width, int dst_height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < dst_width * dst_height) {
        int x = idx % dst_width;
        int y = idx / dst_width;

        float src_x = (float)x * src_width / dst_width;
        float src_y = (float)y * src_height / dst_height;

        dst_img[idx] = bilinear_interpolation(src_img, src_width, src_height, src_x, src_y);
    }
}
