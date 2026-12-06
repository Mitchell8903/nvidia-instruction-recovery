// task: Extract Haar-like features using integral image (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input integral image, size: width and height of the integral image
// bounds: 0 <= x < width, 0 <= y < height
__device__ int get_pixel(int* in, int width, int x, int y) {
    return (x >= 0 && y >= 0 && x < width && y < width) ? in[y * width + x] : 0;
}

// args:   out: output feature, in: input integral image, size: width and height of the integral image
__device__ void compute_feature(int* out, int* in, int width, int height, int x, int y, int w, int h) {
    *out = get_pixel(in, width, x + w - 1, y + h - 1); // OOB READ HERE: x + w - 1
    *out -= get_pixel(in, width, x - 1, y + h - 1);
    *out -= get_pixel(in, width, x + w - 1, y - 1);
    *out += get_pixel(in, width, x - 1, y - 1);
}

extern "C" __global__ void kernel_entry(int* out, int* in, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        compute_feature(&out[y * width + x], in, width, height, x, y, 2, 1);
        compute_feature(&out[(y + height / 4) * width + x], in, width, height, x, y, 1, 2);
    }
}
