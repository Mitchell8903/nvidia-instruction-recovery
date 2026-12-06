// task: Left-Right consistency check and confidence map generation (int16 disparity, float confidence)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const short* disparities_left, const short* disparities_right,
                                          float* confidences, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        short disparity_l = disparities_left[y * width + x];
        short disparity_r = disparities_right[y * width + (x - disparity_l)];

        confidences[y * width + x] = 1.0f; // WAW data race here
    }
}
