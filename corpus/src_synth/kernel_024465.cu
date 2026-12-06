// task: Bilinear 2D image interpolation for upscaling with a fixed 2x factor
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   img_in: Input image data, width: Width of input image, height: Height of input image, img_out: Output image data
// bounds: img_in is accessed with [y * width + x], where 0 <= x < width and 0 <= y < height. img_out is accessed with [y * 2 * width + x], where 0 <= x < width * 2 and 0 <= y < height * 2
// launch: Grid size is (width / blockDim.x, height / blockDim.y)
extern "C" __global__ void kernel_entry(char* img_in, int width, int height, char* img_out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 2 * width || y >= 2 * height) {
        return;
    }

    const float u = x / 2.0f;
    const float v = y / 2.0f;
    const int x1 = static_cast<int>(u);
    const int y1 = static_cast<int>(v);
    const float xu = u - x1;
    const float yv = v - y1;

    const char* img_in_row1 = &img_in[y1 * width];
    const char* img_in_row2 = &img_in[(y1 + 1) * width];

    const char val00 = img_in_row1[x1]; // Original line
    const char val01 = img_in_row1[x1 + 1]; // Original line
    const char val10 = img_in_row2[x1]; // Original line
    const char val11 = img_in_row2[x1 + 1]; // Original line

    img_out[y * 2 * width + x] = static_cast<char>(val00 * (1 - xu) * (1 - yv) +
                                                   val01 * xu * (1 - yv) +
                                                   val10 * (1 - xu) * yv +
                                                   val11 * xu * yv);
}
