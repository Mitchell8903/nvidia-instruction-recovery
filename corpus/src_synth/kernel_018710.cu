// task: Compute texture features (e.g., local variance) for segmentation on `float` images
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   img: input image data, width: image width, height: image height, radius: kernel radius
// bounds: 0 <= x < width, 0 <= y < height
// launch: [width, height], [1, 1]

__device__ float compute_variance(float* img, int width, int height, int radius, int x, int y) {
    float sum = 0.0f;
    float sum_sq = 0.0f;
    __shared__ float shared[5 * 5]; // Shared memory for a 3x3 neighborhood

    int sharedIdx = threadIdx.y * 5 + threadIdx.x;

    for (int dx = -radius; dx <= radius; ++dx) {
        for (int dy = -radius; dy <= radius; ++dy) {
            int nx = x + dx;
            int ny = y + dy;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                shared[sharedIdx] = img[ny * width + nx];
            } else {
                shared[sharedIdx] = 0.0f; // Boundary padding
            }
            __syncthreads();

            int idx = (dy + radius) * 5 + (dx + radius);
            sum += shared[idx];
            sum_sq += shared[idx] * shared[idx];
        }
    }

    float mean = sum / (2 * radius + 1) / (2 * radius + 1);
    return sum_sq / (2 * radius + 1) / (2 * radius + 1) - mean * mean;
}

extern "C" __global__ void kernel_entry(float* img, float* out, int width, int height, int radius) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    out[y * width + x] = compute_variance(img, width, height, radius, x, y);
}
