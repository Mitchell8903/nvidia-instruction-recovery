// task: Compute Amplitude Variance attribute, 2D window, single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   amplitude_data: input 2D array of amplitudes (float)
// bounds: width, height: dimensions of the input array
// launch: grid.x * blockDim.x should be >= width
//         grid.y * blockDim.y should be >= height

__device__ float compute_variance(float* window) {
    float sum = 0.0f;
    for (int i = 0; i < 9; ++i) {
        sum += window[i];
    }
    return sum / 9.0f;
}

extern "C" __global__ void kernel_entry(const float* amplitude_data, int width, int height, float* output_variance) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float window[9];
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            int nx = x + dx;
            int ny = y + dy;
            if (nx >= width || ny >= height) {
                window[(dy + 1) * 3 + (dx + 1)] = 0.0f;
            } else {
                window[(dy + 1) * 3 + (dx + 1)] = amplitude_data[ny * width + nx];
            }
        }
    }

    __syncthreads(); // Remove this to introduce the race

    float variance = compute_variance(window);
    output_variance[y * width + x] = variance;
}
