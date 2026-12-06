// task: Kuwahara filter 5x5 `float` out-of-place
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    const int radius = 2; // 5x5 filter
    float sum[4][4] = {0};
    float count[4][4] = {0};

    for (int i = -radius; i <= radius; ++i) {
        for (int j = -radius; j <= radius; ++j) {
            const int nx = x + i;
            const int ny = y + j;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                const int nidx = ny * width + nx;
                for (int k = -radius; k <= radius; ++k) {
                    for (int l = -radius; l <= radius; ++l) {
                        const int cx = nx + k;
                        const int cy = ny + l;

                        if (cx >= 0 && cx < width && cy >= 0 && cy < height) {
                            // Injected WAW data race: non-atomic write
                            sum[i + radius][j + radius] += in[cy * width + cx];
                            count[i + radius][j + radius]++;
                        }
                    }
                }
            }
        }
    }

    float avg = 0;
    for (int i = -radius; i <= radius; ++i) {
        for (int j = -radius; j <= radius; ++j) {
            avg += sum[i + radius][j + radius] / count[i + radius][j + radius];
        }
    }

    out[idx] = avg;
}
