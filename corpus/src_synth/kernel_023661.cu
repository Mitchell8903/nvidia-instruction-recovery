// task: 2D Chebyshev spectral differentiation for 1st derivative (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input array of size width*height
// bounds: width and height are multiples of blockDim.x and blockDim.y
// launch: block size must divide width and height
extern "C" __global__ void kernel_entry(double *data, double *output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const double dx = 1.0 / (width - 1);
        const double dy = 1.0 / (height - 1);

        // Chebyshev differentiation for first derivative
        const int idx = y * width + x;
        if (x == 0) {
            output[idx] = (2 * data[idx + 1] - data[idx]) / dx;  // Removed __syncthreads()
        } else if (x == width - 1) {
            output[idx] = (data[idx] - 2 * data[idx - 1]) / dx;
        } else {
            output[idx] = (4 * data[idx] - data[idx + 1] - data[idx - 1]) / (3 * dx);
        }
    }
}
