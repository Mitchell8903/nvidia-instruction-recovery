// task: Lucas-Kanade iteration using a custom user-defined window (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   u_d: input image data in global memory, float*
// bounds: u_d is accessible with indices [0, width*height)
// launch: gridDim.x * blockDim.x >= width and gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(const float* u_d, float* output, int width, int height, int window_size) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int center_idx = y * width + x;
        float sum = 0.0f;

        for (int i = -window_size / 2; i <= window_size / 2; ++i) {
            for (int j = -window_size / 2; j <= window_size / 2; ++j) {
                int neighbor_idx = (y + i) * width + (x + j);
                // Introduce oob_read by shifting the index by +1
                sum += u_d[neighbor_idx + 1];
            }
        }

        output[center_idx] = sum / (window_size * window_size);
    }
}
