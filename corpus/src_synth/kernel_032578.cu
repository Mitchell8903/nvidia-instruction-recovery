// task: Fluorescence intensity quantification (float, region-of-interest sum)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float pointer to the image data; width: int width of the image; height: int height of the image; roi_x: int x-coordinate of the top-left corner of the ROI; roi_y: int y-coordinate of the top-left corner of the ROI; roi_width: int width of the ROI; roi_height: int height of the ROI
// bounds: roi_x + roi_width <= width, roi_y + roi_height <= height
// launch: grid-stride loop over the image data

extern "C" __global__ void kernel_entry(float* input, int width, int height, int roi_x, int roi_y, int roi_width, int roi_height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= roi_x && x < roi_x + roi_width && y >= roi_y && y < roi_y + roi_height) {
        float value = input[y * width + x];
        // Missing __syncthreads() here to introduce WAR race
        // Perform operation here, e.g., summing up the values
        // For example:
        // __shared__ float shared_sum[16]; // Adjust size as needed
        // ...
    }
}
