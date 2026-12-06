// task: Perform 8x8 Intra-prediction using Horizontal mode (float, global memory, for Y plane)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   ptrY: pointer to Y plane in global memory, width: width of the block, height: height of the block
// bounds: width and height must be at least 8
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height
extern "C" __global__ void kernel_entry(float* ptrY, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float top = 0.0f;
        if (y > 0) {
            top = ptrY[(long long)y - 1L * width + x];
        }
        const float pred = 2.0f * top - ptrY[(long long)y - 2L * width + x];

        // Ensure bounds for writing to global memory
        if (x >= 7) {
            ptrY[y * width + x] = pred;
        }
    }
}
