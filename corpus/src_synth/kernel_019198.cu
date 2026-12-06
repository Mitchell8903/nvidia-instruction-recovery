// task: SSD cost for uint8 images (5x5 window, shared memory cache)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   imgData: pointer to input image data, width: width of the image, height: height of the image
// bounds: width and height are positive integers
// launch: gridDim.x = (width + 4) / 5, gridDim.y = (height + 4) / 5, blockDim.x = 5, blockDim.y = 5

__device__ float calculateCost(const char* imgData, int idx, int width, int height) {
    int x = idx % width;
    int y = idx / width;
    if (x < width && y < height) {
        // Calculate SSD cost using a 5x5 window centered at (x, y)
        float sum = 0.0f;
        for (int i = -2; i <= 2; ++i) {
            for (int j = -2; j <= 2; ++j) {
                int nx = x + i;
                int ny = y + j;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    sum += ((float)imgData[ny * width + nx] - (float)imgData[y * width + x]) * ((float)imgData[ny * width + nx] - (float)imgData[y * width + x]);
                }
            }
        }
        return sum / 25.0f;
    } else {
        return 0.0f; // Boundary pixels have no cost
    }
}

extern "C" __global__ void kernel_entry(const char* imgData, float* costs, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce divergence
        costs[idx] = calculateCost(imgData, idx, width, height);
    }
}
