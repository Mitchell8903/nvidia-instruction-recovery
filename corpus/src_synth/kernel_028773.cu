// task: Raster 3x3 Prewitt edge detection (float, shared memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data: input image data, out_data: output edge detected image data
// bounds: width > 0, height > 0, width and height are multiples of 3
// launch: gridDim.x = (width + 8) / 9, blockDim.x = 9, gridDim.y = (height + 2) / 3, blockDim.y = 3

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int width, int height) {
    __shared__ float shared[9];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = y * static_cast<long long>(width) + x;

    // Load neighboring pixels into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int sx = x + j;
            int sy = y + i;
            if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                shared[(i + 1) * 3 + (j + 1)] = in_data[sy * static_cast<long long>(width) + sx];
            } else {
                shared[(i + 1) * 3 + (j + 1)] = 0.0f;
            }
        }
    }

    __syncthreads();

    // Apply Prewitt edge detection
    float gx = -shared[2] - 2 * shared[5] - shared[8] + shared[6] + 2 * shared[3] + shared[0];
    float gy = -shared[0] - 2 * shared[1] - shared[2] + shared[6] + 2 * shared[7] + shared[8];

    // Inject WAW data race
    out_data[idx] = gx * gy; // Non-atomic write instead of atomicAdd/Exch/CAS

}
