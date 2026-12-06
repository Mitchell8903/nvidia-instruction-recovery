// task: Compute local range filter (max - min) for float image
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   image: input float image, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: grid stride loop over image pixels

extern "C" __global__ void kernel_entry(float* image, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return; // bounds check

    float min_val = __FLT_MAX__;
    float max_val = __FLT_MIN__;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx >= width || ny >= height) continue; // bounds check

            float val = image[ny * width + nx]; // out-of-bounds read
            min_val = fminf(min_val, val);
            max_val = fmaxf(max_val, val);
        }
    }

    image[y * width + x] = max_val - min_val;
}
