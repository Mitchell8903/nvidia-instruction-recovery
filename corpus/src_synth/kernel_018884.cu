// task: Refine a rough segmentation mask using superpixel boundaries (e.g., assigning mask to majority superpixel)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   mask (output), superpixels (input), width (int), height (int)
// bounds: 0 <= x < width, 0 <= y < height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(char* mask, const char* superpixels, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = static_cast<long long>(y) * width + x;
        char superpixel_id = superpixels[idx];

        // Initialize shared memory
        __shared__ int count[256];  // Assuming max 256 superpixels for simplicity
        if (threadIdx.x < 256) {
            count[threadIdx.x] = 0;
        }
        __syncthreads();

        // Count occurrences of each superpixel ID in shared memory
        atomicAdd(&count[superpixel_id], 1);
        __syncthreads();

        // Determine the most common superpixel ID
        char majority_superpixel = superpixel_id;
        for (int i = 0; i < 256; ++i) {
            if (count[i] > count[majority_superpixel]) {
                majority_superpixel = static_cast<char>(i);
            }
        }

        // Assign the majority superpixel ID to the mask
        mask[idx + 1] = majority_superpixel;  // OOB read here
    }
}
