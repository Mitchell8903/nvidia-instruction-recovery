// task: Apply morphological opening on RGB float image (channel-wise)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_in: input RGB image, h_in: height of the image, w_in: width of the image, s_in: pitch of the input image, d_out: output RGB image, h_out: height of the output image, w_out: width of the output image, s_out: pitch of the output image
// bounds: h_in and w_in must be positive integers. h_out and w_out must be less than or equal to h_in and w_in, respectively.
// launch: grid-stride loop, one thread per pixel

extern "C" __global__ void kernel_entry(float* d_in, int h_in, int w_in, int s_in, float* d_out, int h_out, int w_out, int s_out) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= h_out || col >= w_out) return;

    const int in_idx = row * s_in / 4 + col * 3;
    const float* in_pixel = d_in + in_idx;
    float* out_pixel = d_out + row * s_out / 4 + col * 3;

    float min_val[3] = {in_pixel[0], in_pixel[1], in_pixel[2]};
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int neighbor_row = row + i;
            const int neighbor_col = col + j;

            if (neighbor_row >= h_in || neighbor_col >= w_in) continue;

            const int neighbor_idx = neighbor_row * s_in / 4 + neighbor_col * 3;
            const float* neighbor_pixel = d_in + neighbor_idx;

            min_val[0] = fminf(min_val[0], neighbor_pixel[0]);
            min_val[1] = fminf(min_val[1], neighbor_pixel[1]);
            min_val[2] = fminf(min_val[2], neighbor_pixel[2]);
        }
    }

    out_pixel[0] = min_val[0]; // Remove __syncthreads() if present
    out_pixel[1] = min_val[1];
    out_pixel[2] = min_val[2];

    out_pixel[0] = min_val[0]; // Swap the order of read and write to introduce WAR race
}
