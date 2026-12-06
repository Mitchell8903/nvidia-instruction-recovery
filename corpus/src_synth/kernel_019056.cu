// task: Downsample RGB image (float, Gaussian blur + subsample 2x)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data - input RGB float image data, out_data - output downsampled RGB float image data, width - input image width, height - input image height, stride - input and output image strides (in floats)
// bounds: width and height are positive integers, stride is a multiple of 3
// launch: gridDim.x * blockDim.x >= width / 2, gridDim.y * blockDim.y >= height / 2
extern "C" __global__ void kernel_entry(const float* in_data, float* out_data, int width, int height, int stride) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width / 2 || y >= height / 2) return;

    float r_sum = 0.0f, g_sum = 0.0f, b_sum = 0.0f;
    for (int ky = -1; ky <= 1; ++ky) {
        const int iy = 2 * y + ky;
        if (iy < 0 || iy >= height) continue;

        const float* row = in_data + iy * stride;
        for (int kx = -1; kx <= 1; ++kx) {
            const int ix = 2 * x + kx;
            if (ix < 0 || ix >= width) continue;

            r_sum += row[ix * 3];
            g_sum += row[ix * 3 + 1];
            b_sum += row[ix * 3 + 2];
        }
    }

    __syncthreads(); // Removed synchronization barrier

    out_data[y * stride / 2 + x * 3] = r_sum / 9.0f;
    out_data[y * stride / 2 + x * 3 + 1] = g_sum / 9.0f;
    out_data[y * stride / 2 + x * 3 + 2] = b_sum / 9.0f;
}
