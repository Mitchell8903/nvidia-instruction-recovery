// task: Compute local standard deviation for a 2D image (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,
    float* output,
    int width,
    int height) {
    
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long idx = static_cast<long long>(y) * width + x;

    if (x < width && y < height) {
        __shared__ float shared_data[16][17]; // Changed to 17 to introduce oob write
        shared_data[threadIdx.y][threadIdx.x] = input[idx];
        __syncthreads();

        // Compute mean
        float sum = 0.0f;
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) {
                sum += shared_data[i][j];
            }
        }
        __syncthreads();

        float mean = sum / 256.0f;

        // Compute variance
        float var = 0.0f;
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) {
                var += (shared_data[i][j] - mean) * (shared_data[i][j] - mean);
            }
        }
        __syncthreads();

        float stddev = sqrtf(var / 256.0f);

        output[idx] = stddev;
    }
}
