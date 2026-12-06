// task: Segment point cloud into ground/non-ground using elevation threshold (float, output mask)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   elevations - float pointer to input elevations
//         mask       - char pointer to output segmentation mask
//         width      - int input width in points
//         height     - int input height in points
// bounds: 0 <= width, height <= 1024
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(const float* elevations, char* mask, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = static_cast<long long>(y) * width + x;
        float elevation = elevations[idx];
        char ground_mask = (elevation > 1.0f); // Assuming ground elevation threshold is 1.0
        mask[idx] = ground_mask; // Removed if condition to introduce WAW race
    }
}
