// task: Perform Nearest Neighbor image downsampling for float image
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: source image data, dst: destination image data, width: input image width, height: input image height, scale_factor: scaling factor (must be a positive integer)
// bounds: width and height must be multiples of the scale_factor
// launch: gridDim.x = (width + scale_factor - 1) / scale_factor, blockDim.x = scale_factor

extern "C" __global__ void kernel_entry(const float* src, float* dst, int width, int height, int scale_factor) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;

    if (x >= width || y >= height) return;

    long long idx = y * width + x;
    float sum = 0.0f;
    int count = 0;

    for (int i = -scale_factor / 2; i <= scale_factor / 2; ++i) {
        for (int j = -scale_factor / 2; j <= scale_factor / 2; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += src[ny * width + nx];
                count++;
            }
        }
    }

    dst[idx + 1] = sum / count;  // Out-of-bounds write
}
