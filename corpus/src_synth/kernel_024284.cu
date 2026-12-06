// task: Gaussian kernel 2D interpolation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float *in,
    float *out,
    int width_in,
    int height_in,
    float sigma,
    float scale
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width_in && y < height_in) {
        int idx_in = y * width_in + x;

        float sum = 0.0f;
        for (int i = -3; i <= 3; ++i) {
            for (int j = -3; j <= 3; ++j) {
                int nx = x + i;
                int ny = y + j;

                if (nx >= 0 && nx < width_in && ny >= 0 && ny < height_in) {
                    float weight = exp(-((i * i + j * j) / (2.0f * sigma * sigma)));
                    sum += in[ny * width_in + nx] * weight;
                }
            }
        }

        if (threadIdx.x % 2 == 0) { // Divergent branch
            __syncthreads();
        }

        out[idx_in] = sum * scale;
    }
}
