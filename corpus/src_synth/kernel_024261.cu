// task: Bilinear 2D image interpolation with shared memory tile for source data (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_image: input float image data, out_image: output interpolated float image data, src_width: width of source image, src_height: height of source image, dest_width: width of destination image, dest_height: height of destination image
// bounds: src_width and src_height must be positive, dest_width and dest_height must be positive
// launch: grid stride loop, one thread per output pixel

extern "C" __global__ void kernel_entry(const float* in_image, float* out_image, int src_width, int src_height, int dest_width, int dest_height) {
    // Calculate global index for the current pixel
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check for output image
    if (x >= dest_width || y >= dest_height) return;

    // Calculate source coordinates
    float src_x = static_cast<float>(x) / (dest_width - 1.0f) * (src_width - 1.0f);
    float src_y = static_cast<float>(y) / (dest_height - 1.0f) * (src_height - 1.0f);

    // Calculate integer and fractional parts
    int x0 = static_cast<int>(src_x);
    int y0 = static_cast<int>(src_y);
    float u = src_x - x0;
    float v = src_y - y0;

    // Bounds check for source image
    if (x0 < 0 || x0 >= src_width - 1 || y0 < 0 || y0 >= src_height - 1) {
        out_image[y * dest_width + x] = 0.0f;
        return;
    }

    // Calculate bilinear interpolation weights
    float q00 = (1 - u) * (1 - v);
    float q01 = u * (1 - v);
    float q10 = (1 - u) * v;
    float q11 = u * v;

    // Load source pixels into shared memory
    extern __shared__ float s_data[];
    int s_index = threadIdx.y * blockDim.x + threadIdx.x;
    s_data[s_index] = in_image[y0 * src_width + x0];
    s_data[s_index + blockDim.x] = in_image[y0 * src_width + (x0 + 1)];
    s_data[s_index + 2 * blockDim.x] = in_image[(y0 + 1) * src_width + x0];
    s_data[s_index + 3 * blockDim.x] = in_image[(y0 + 1) * src_width + (x0 + 1)];

    // Calculate output pixel value
    out_image[y * dest_width + x] = q00 * s_data[s_index] +
                                   q01 * s_data[s_index + blockDim.x] +
                                   q10 * s_data[s_index + 2 * blockDim.x] +
                                   q11 * s_data[s_index + 3 * blockDim.x];
}
