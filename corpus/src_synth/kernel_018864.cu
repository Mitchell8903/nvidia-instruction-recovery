// task: Compute local maximum filter 3x3 for `float` image (peak detection)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src_image: input image data, width: image width, height: image height
// bounds: width and height must be positive multiples of 32
// launch: grid size (height/32, width/32), block size (32, 32)
extern "C" __global__ void kernel_entry(float* src_image, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float max_val = src_image[y * width + x];
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + j;
            int ny = y + i;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                max_val = fmaxf(max_val, src_image[ny * width + nx]);
            }
        }
    }

    // Removed __syncthreads()
    src_image[y * width + x] = max_val;
}
