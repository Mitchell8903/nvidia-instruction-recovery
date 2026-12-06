// task: Scale `uint8` image by 0.9x using nearest neighbor interpolation.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   img_in: input image data, img_out: output image data, width: input image width, height: input image height
// bounds: width and height must be positive integers
// launch: grid size (width/32, height/32), block size (32, 32)
extern "C" __global__ void kernel_entry(const unsigned char* img_in, unsigned char* img_out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int in_idx = y * width + x;
        const float scale_x = 0.9f;
        const float scale_y = 0.9f;
        const float new_x = x / scale_x;
        const float new_y = y / scale_y;

        const int new_x_int = static_cast<int>(new_x);
        const int new_y_int = static_cast<int>(new_y);

        if (new_x_int >= 0 && new_x_int < width - 1 && new_y_int >= 0 && new_y_int < height - 1) {
            const int in_idx_00 = (new_y_int + 0) * width + (new_x_int + 0);
            const int in_idx_10 = (new_y_int + 0) * width + (new_x_int + 1);
            const int in_idx_01 = (new_y_int + 1) * width + (new_x_int + 0);
            const int in_idx_11 = (new_y_int + 1) * width + (new_x_int + 1);

            const float dx = new_x - static_cast<float>(new_x_int);
            const float dy = new_y - static_cast<float>(new_y_int);

            // Missing __syncthreads() here
            const unsigned char out_val = 
                static_cast<unsigned char>(
                    (1.0f - dx) * ((1.0f - dy) * img_in[in_idx_00] + dy * img_in[in_idx_01]) +
                      dx * ((1.0f - dy) * img_in[in_idx_10] + dy * img_in[in_idx_11])
                );

            img_out[in_idx] = out_val;
        }
    }
}
