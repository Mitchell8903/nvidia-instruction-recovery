// task: Refine keypoint locations to sub-pixel accuracy (float32, gradient-based interpolation)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_image_data (char*): Pointer to the input image data.
// bounds: input_image_data is a 2D array with dimensions width x height and each pixel has 4 channels (RGBA).
// launch: Launch with grid stride loops, assuming power-of-two dimensions for both grid and block.

extern "C" __global__ void kernel_entry(char* input_image_data, float* output_keypoints, int width, int height, int num_keypoints) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return; // Bounds check

    for (int k = 0; k < num_keypoints; ++k) {
        float x_k = output_keypoints[k * 3];
        float y_k = output_keypoints[k * 3 + 1];
        float alpha_x = x_k - floor(x_k);
        float alpha_y = y_k - floor(y_k);

        int x_floor = static_cast<int>(floor(x_k));
        int y_floor = static_cast<int>(floor(y_k));

        if (x_floor >= width - 2 || y_floor >= height - 2) continue; // Bounds check for interpolation

        char* pixel00 = input_image_data + (y_floor * width + x_floor) * 4;
        char* pixel10 = input_image_data + (y_floor * width + (x_floor + 1)) * 4;
        char* pixel01 = input_image_data + ((y_floor + 1) * width + x_floor) * 4;
        char* pixel11 = input_image_data + ((y_floor + 1) * width + (x_floor + 1)) * 4;

        float interpolated_value = 
            static_cast<float>(pixel00[0]) * (1 - alpha_x) * (1 - alpha_y) +
            static_cast<float>(pixel10[0]) * (alpha_x) * (1 - alpha_y) +
            static_cast<float>(pixel01[0]) * (1 - alpha_x) * (alpha_y) +
            static_cast<float>(pixel11[0]) * (alpha_x) * (alpha_y);

        output_keypoints[k * 3] = x_k + interpolated_value;
    }
}
