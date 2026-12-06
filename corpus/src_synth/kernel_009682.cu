// task: Align imaging MS data to histology images (float, 2D registration, texture memory)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* ms_data, float* hist_data, float* output, int ms_width, int ms_height, int hist_width, int hist_height, float scale) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= ms_width || y >= ms_height) return;

    __shared__ float shared_hist[16][16];
    int sh_x = threadIdx.x % 16;
    int sh_y = threadIdx.y % 16;
    int sh_idx = sh_y * 16 + sh_x;

    if (x < hist_width && y < hist_height) {
        shared_hist[sh_y][sh_x] = hist_data[y * hist_width + x];
    } else {
        shared_hist[sh_y][sh_x] = 0.0f;
    }
    __syncthreads();

    float ms_val = ms_data[y * ms_width + x];

    float best_match = -1.0f;
    int best_idx = -1;

    for (int i = 0; i <= hist_width / 16; ++i) { // Injection: change '<' to '<='
        for (int j = 0; j <= hist_height / 16; ++j) { // Injection: change '<' to '<='
            float dist = 0.0f;
            for (int sh_y2 = 0; sh_y2 < 16; ++sh_y2) {
                for (int sh_x2 = 0; sh_x2 < 16; ++sh_x2) {
                    float hist_val = shared_hist[sh_y2][sh_x2];
                    if (hist_val != 0.0f) {
                        int x_off = i * 16 + sh_x2;
                        int y_off = j * 16 + sh_y2;
                        float diff = ms_val - hist_val;
                        dist += diff * diff;
                    }
                }
            }
            if (dist < best_match || best_match == -1.0f) {
                best_match = dist;
                best_idx = i * hist_height / 16 + j;
            }
        }
    }

    int output_x = x + (best_idx % (hist_width / 16)) * 16 / scale;
    int output_y = y + (best_idx / (hist_width / 16)) * 16 / scale;

    if (output_x >= 0 && output_x < ms_width && output_y >= 0 && output_y < ms_height) {
        output[y * ms_width + x] = ms_val;
    }
}
