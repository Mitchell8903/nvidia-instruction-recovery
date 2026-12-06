// task: Apply 3x3 Mean filter to float image with replicate padding
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   imgData: input image data, width: image width, height: image height
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* imgData, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int xi = x + i, yi = y + j;
                xi = max(0, min(width - 1, xi));
                yi = max(0, min(height - 1, yi));
                sum += imgData[yi * width + xi];
            }
        }
        // Inject WAW data race by removing atomicAdd
        imgData[y * width + x] = sum / 9.0f;
    }
}
