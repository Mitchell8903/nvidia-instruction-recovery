// task: 5x5 Box blur `double` out-of-place with wrap-around boundary
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src (input double array), dest (output double array), width (int, width of the image)
// bounds: src and dest must have enough space for 5x5 elements around each pixel
// launch: grid stride loop with block size (1, 1)

extern "C" __global__ void kernel_entry(double* src, double* dest, int width) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < width) {
        double sum = 0.0;
        for (int dx = -2; dx <= 2; ++dx) {
            for (int dy = -2; dy <= 2; ++dy) {
                int nx = x + dx;
                int ny = y + dy;

                // Wrap-around boundary
                if (nx < 0) nx = width + nx % width;
                if (ny < 0) ny = width + ny % width;
                if (nx >= width) nx = nx % width;
                if (ny >= width) ny = ny % width;

                sum += src[ny * width + nx]; // Out-of-bounds read here
            }
        }
        dest[y * width + x] = sum / 25.0;
    }
}
