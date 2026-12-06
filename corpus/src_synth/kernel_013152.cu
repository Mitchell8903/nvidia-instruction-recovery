// task: Isosurface point classification for each grid cell using a threshold (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *input_data, float *thresholds, int *output_labels, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;
        const char value = input_data[idx];
        const float threshold = thresholds[idx];

        if (value > threshold) {
            output_labels[idx] = 1;
        } else {
            output_labels[idx] = 0;
        }
    }

    // Injected barrier divergence
    __syncthreads();
}
