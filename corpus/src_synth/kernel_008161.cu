// task: Perform 3x3 Min filter on RGB float image (channel-wise)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   img_in: input image data in GPU memory, width: image width, height: image height
// bounds: width and height must be at least 3
// launch: gridDim.x * blockDim.x >= width / 3 + 1, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* img_in, float* img_out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float min_r = 1.0f, min_g = 1.0f, min_b = 1.0f;
        int start_x = x - 1;
        int start_y = y - 1;

        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                int px = start_x + i;
                int py = start_y + j;
                if (px >= 0 && px < width && py >= 0 && py < height) {
                    float r = img_in[(py * width + px) * 3 + 0];
                    float g = img_in[(py * width + px) * 3 + 1];
                    float b = img_in[(py * width + px) * 3 + 2];
                    if (r < min_r) min_r = r;
                    if (g < min_g) min_g = g;
                    if (b < min_b) min_b = b;
                }
            }
        }

        int tid = threadIdx.x;
        if (tid % 2 == 0) { __syncthreads(); } // Divergent barrier

        img_out[(y * width + x) * 3 + 0] = min_r;
        img_out[(y * width + x) * 3 + 1] = min_g;
        img_out[(y * width + x) * 3 + 2] = min_b;
    }
}
