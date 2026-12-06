// task: Extract 16x16 LH subband from Haar wavelet coefficients (1 level deep), then compute mean for wHash
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   coeffs: Input 2D array of Haar wavelet coefficients
// bounds: Coefficients are stored in a 64x64 grid, and we extract a 16x16 subband starting from (0, 0)
// launch: 32 x 32 block configuration with 1024 threads total

extern "C" __global__ void kernel_entry(char* coeffs) {
    const int width = 64;
    const int height = 64;
    const int subband_width = 16;
    const int subband_height = 16;

    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // Compute global index
    long long x = (long long)bx * blockDim.x + tx;
    long long y = (long long)by * blockDim.y + ty;

    // Bounds check for the subband
    if (x < width && y < height) {
        // Compute mean of the subband
        float sum = 0.0f;
        int count = 0;

        for (int j = 0; j < subband_height; ++j) {
            long long py = y + j;
            for (int i = 0; i < subband_width; ++i) {
                long long px = x + i;
                sum += static_cast<float>(coeffs[py * width + px]);
                count++;
            }
        }

        // Write the mean to a shared memory buffer (if needed)
        __shared__ float shared_sum[32][32];
        shared_sum[ty][tx] = sum / count;

        // Optionally, further reduce if more than one block is used
        if (blockDim.x == 32 && blockDim.y == 32) {
            for (int s = blockDim.x / 2; s > 0; s >>= 1) {
                if (tx < s) {
                    shared_sum[ty][tx] += shared_sum[ty][tx + s];
                }
                __syncthreads();
            }

            // Removed the syncthreads here
            if (tx == 0) {
                // Write the final mean to global memory or a result buffer
                coeffs[y * width + x] = static_cast<char>(shared_sum[ty][0]);
            }
        }
    }
}
