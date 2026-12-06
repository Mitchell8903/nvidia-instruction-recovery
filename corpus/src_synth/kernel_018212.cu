// task: Compute Hu moments (float32, 7 invariant moments)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   image_data: input image data, width: image width, height: image height, moment_buffer: output buffer for moments
// bounds: width and height must be positive, image_data must have enough elements to cover the entire image
// launch: grid-stride loop, block size should be at least 1x1

extern "C" __global__ void kernel_entry(float* image_data, int width, int height, float* moment_buffer) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float pixel_value = image_data[y * width + x];
    if (pixel_value <= 0.0f) return;

    // Compute moments using grid-stride loop
    for (int i = -1; i <= 2; ++i) {
        for (int j = -1; j <= 2; ++j) {
            const int idx_x = x + i;
            const int idx_y = y + j;

            if (idx_x >= width || idx_y >= height) continue;

            const float weight = pixel_value * (i * i + j * j + 2.0f);
            atomicAdd(&moment_buffer[0], weight); // m0
            atomicAdd(&moment_buffer[1], weight * x); // m1x
            atomicAdd(&moment_buffer[2], weight * y); // m1y
            atomicAdd(&moment_buffer[3], weight * (x * x + y * y)); // m2
            atomicAdd(&moment_buffer[4], weight * (x * y)); // m2xy
            atomicAdd(&moment_buffer[5], weight * (x * x - y * y)); // m2xxmyy
            atomicAdd(&moment_buffer[6], weight * (x * x * x + 3.0f * x * y * y)); // m3xxx + 3m3xyy
        }
    }
}
