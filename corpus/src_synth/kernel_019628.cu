// task: Compute Jacobian w.r.t. intrinsic parameters (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   img_data: input image data as float pointer, shape [height, width]
// bounds: height > 0, width > 0
// launch: grid stride loop over all pixels in the image

extern "C" __global__ void kernel_entry(float* img_data, int height, int width) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Example operation: compute the average of neighboring pixels
        float sum = 0.0f;
        int count = 0;

        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int ny = y + dy;
                int nx = x + dx;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    sum += img_data[ny * width + nx];
                    count++;
                }
            }
        }

        // Injected WAW data race vulnerability
        img_data[y * width + x] = (threadIdx.x + blockIdx.x) % 2;  // Non-atomic write
    }
}
