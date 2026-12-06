// task: Perform 3x3 Median filter on 3-channel RGB float image, per-channel sort
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int channels = 3;
    const int window_size = 3;
    const int half_window = window_size / 2;

    float channel_values[channels][window_size * window_size];

    // Load the neighboring pixels into shared memory
    for (int c = 0; c < channels; ++c) {
        for (int dy = -half_window; dy <= half_window; ++dy) {
            for (int dx = -half_window; dx <= half_window; ++dx) {
                int nx = x + dx;
                int ny = y + dy;

                if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                    channel_values[c][(dy + half_window) * window_size + (dx + half_window)] = __int_as_float(0x7F7FFFFF); // Infinity
                } else {
                    int idx = ((ny * width + nx) * channels + c);
                    channel_values[c][(dy + half_window) * window_size + (dx + half_window)] = input[idx];
                }
            }
        }
    }

    __syncthreads();

    // Sort the values in shared memory
    for (int c = 0; c < channels; ++c) {
        for (int i = half_window * window_size; i > 1; i >>= 1) {
            for (int j = 0; j < i / 2; ++j) {
                int idx1 = j * 2;
                int idx2 = idx1 + 1;
                if (channel_values[c][idx1] > channel_values[c][idx2]) {
                    float tmp = channel_values[c][idx1];
                    channel_values[c][idx1] = channel_values[c][idx2];
                    channel_values[c][idx2] = tmp;
                }
            }
        }
    }

    // Write the median value to output
    for (int c = 0; c < channels; ++c) {
        int idx = ((y * width + x) * channels + c);
        output[idx] = channel_values[c][half_window * window_size]; // Original line

        // Injected out-of-bounds write
        if (x == width - 1 && y == height - 1) {
            channel_values[c][half_window * window_size + 1] = __int_as_float(0x7F7FFFFF); // Out-of-bounds write
        }
    }
}
