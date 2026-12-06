// task: Channel-wise convolution (group=channels), 3x3 kernel, half
// injection_type: safe

#include <cuda_runtime.h>

// args:   src_data - input data, [rows*cols], float*
// bounds: rows >= 3, cols >= 3, channels > 0
// launch: (channels, rows-2, cols-2), (1, 1, 1)
extern "C" __global__ void kernel_entry(float *src_data, float *dst_data, int rows, int cols, int channels) {
    const int row = blockIdx.y + 2;
    const int col = blockIdx.x + 2;
    const int channel = threadIdx.x;

    if (channel < channels && row < rows && col < cols) {
        __shared__ float shared[3][3];
        
        // Load data into shared memory
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int src_idx = ((row + i) * cols + col + j) * channels + channel;
                if ((row + i >= 0 && row + i < rows) && (col + j >= 0 && col + j < cols)) {
                    shared[i+1][j+1] = src_data[src_idx];
                } else {
                    shared[i+1][j+1] = 0.0f; // Padding with zero
                }
            }
        }
        
        __syncthreads();
        
        // Perform convolution
        float sum = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                sum += shared[i+1][j+1] * 0.25f; // Kernel value
            }
        }
        
        dst_data[row * cols * channels + col * channels + channel] = sum;
    }
}
