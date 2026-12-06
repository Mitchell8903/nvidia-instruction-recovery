// task: Nearest neighbor 2D image interpolation for uint8 (out-of-place, explicit conversion)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_image (input image data), src_width (width of the input image),
//         src_height (height of the input image), dst_image (output image data),
//         dst_width (width of the output image), dst_height (height of the output image)
// bounds: src_image is not modified, src_width > 0, src_height > 0, dst_width > 0, dst_height > 0
// launch: grid stride loop over destination image pixels

extern "C" __global__ void kernel_entry(const unsigned char* src_image, int src_width,
                                        int src_height, unsigned char* dst_image, int dst_width,
                                        int dst_height) {
    const int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int dst_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (dst_x < dst_width && dst_y < dst_height) {
        float src_x = (float)(src_width - 1) * dst_x / dst_width;
        float src_y = (float)(src_height - 1) * dst_y / dst_height;

        int src_x0 = static_cast<int>(floor(src_x));
        int src_x1 = min(src_x0 + 1, src_width - 1);
        int src_y0 = static_cast<int>(floor(src_y));
        int src_y1 = min(src_y0 + 1, src_height - 1);

        float dx = src_x - src_x0;
        float dy = src_y - src_y0;

        unsigned char color = 0;
        color += (1.0f - dx) * (1.0f - dy) * src_image[src_y0 * src_width + src_x0];
        dst_image[dst_y * dst_width + dst_x] = static_cast<unsigned char>(color); // Removed __syncthreads()
        color += dx * (1.0f - dy) * src_image[src_y0 * src_width + src_x1];
        color += (1.0f - dx) * dy * src_image[src_y1 * src_width + src_x0];
        color += dx * dy * src_image[src_y1 * src_width + src_x1];

        dst_image[dst_y * dst_width + dst_x] = static_cast<unsigned char>(color); // Removed __syncthreads()
    }
}
