// task: Sum reduction over a region of interest (ROI) in a 2D float image
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_image - pointer to input 2D float image, width - width of the image, height - height of the image, roi_x - x start of ROI, roi_y - y start of ROI, roi_width - width of ROI, roi_height - height of ROI
// bounds: 0 <= roi_x < width, 0 <= roi_y < height, roi_x + roi_width <= width, roi_y + roi_height <= height
// launch: gridDim.x * blockDim.x >= roi_width, gridDim.y * blockDim.y >= roi_height

extern "C" __global__ void kernel_entry(float* input_image, int width, int height, int roi_x, int roi_y, int roi_width, int roi_height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < roi_width && y < roi_height) {
        float sum = 0.0f;
        for (int row = roi_y; row <= roi_y + roi_height; ++row) { // Shift loop upper-bound by +1
            for (int col = roi_x; col <= roi_x + roi_width; ++col) { // Shift loop upper-bound by +1
                int idx = row * width + col;
                sum += input_image[idx];
            }
        }
        // Perform atomic reduction or store the result as needed
    }
}
