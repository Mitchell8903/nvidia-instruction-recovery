// task: RTM cross-correlation for image formation, double precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_image: input image data, float* (double* for double precision)
// bounds: input_image is a 2D array with dimensions width x height
// launch: gridDim.x * blockDim.x >= width and gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(double* output, const double* input_image, int width, int height) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;

    int x = tx + bx * blockDim.x;
    int y = ty + by * blockDim.y;

    if (x >= width || y >= height) {
        return;
    }

    double sum = 0.0;
    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx) {
            int nx = x + kx;
            int ny = y + ky;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += input_image[ny * width + nx];
            }
        }
    }

    output[y * width + x] = sum / 9.0; // 3x3 kernel
}
