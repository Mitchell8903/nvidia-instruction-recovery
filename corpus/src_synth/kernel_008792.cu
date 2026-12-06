// task: Edge-preserving smoothing (guided filter, local mean/variance, float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* I,     // input image data
    const float* p,     // guidance image data
    float* q,         // output smoothed image data
    int width,        // image width
    int height,       // image height
    int channels,     // number of color channels
    float eps         // regularization parameter
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    int gid = idy * width * channels + idx * channels;

    float sum_p = 0.0f, sum_Ip = 0.0f, sum_p2 = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int x = idx + i;
            int y = idy + j;

            if (x < 0 || x >= width || y < 0 || y >= height) continue;

            int p_idx = y * width * channels + x * channels;
            sum_p += p[p_idx];
            sum_Ip += I[p_idx] * p[p_idx];
            sum_p2 += p[p_idx];
        }
    }

    float mean_p = sum_p / 9.0f;
    float var_p = sum_p2 / 9.0f - mean_p * mean_p;

    float sum_Ipq = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int x = idx + i;
            int y = idy + j;

            if (x < 0 || x >= width || y < 0 || y >= height) continue;

            int p_idx = y * width * channels + x * channels;
            sum_Ipq += I[p_idx] * p[p_idx];
        }
    }

    float mean_Ipq = sum_Ipq / 9.0f;

    float a = (mean_Ipq - mean_p * mean_p) / (var_p + eps);
    float b = mean_p - a * mean_p;

    q[gid + channels] = I[gid] * a + b; // Out-of-bounds write
}
