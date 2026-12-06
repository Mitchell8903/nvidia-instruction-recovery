// task: Apply gravity segregation model (double, vertical equilibrium calculation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data: input data array
// bounds: in_data is a 2D array with dimensions width x height
// launch: gridDim.x * blockDim.x must be >= width, gridDim.y * blockDim.y must be >= height

extern "C" __global__ void kernel_entry(double* in_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        double sum = 0.0;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                const int nx = x + dx;
                const int ny = y + dy;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    sum += in_data[ny * width + nx];
                }
            }
        }
        __syncthreads(); // Removed from here
        in_data[y * width + x] = sum / 9.0; // Assuming a 3x3 neighborhood
    }
}
