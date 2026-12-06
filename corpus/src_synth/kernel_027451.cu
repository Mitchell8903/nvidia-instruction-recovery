// task: Compute SSIM between original and reconstructed 8x8 blocks (float, sliding window using shared memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* __restrict__ orig, const float* __restrict__ rec, float* __restrict__ ssim) {
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    __shared__ float s_orig[8 * 8];
    __shared__ float s_rec[8 * 8];

    long long idx = (by * gridDim.x + bx) * blockDim.x * blockDim.y + ty * blockDim.x + tx;
    if (idx < 64) {
        s_orig[ty * 8 + tx] = orig[idx];
        s_rec[ty * 8 + tx] = rec[idx];
    }

    __syncthreads();

    float mu1 = 0.0f, mu2 = 0.0f;
    if (tx == 0) { // Introduce barrier divergence here
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                mu1 += s_orig[i * 8 + j];
                mu2 += s_rec[i * 8 + j];
            }
        }
    }
    __syncthreads();

    mu1 /= 64.0f;
    mu2 /= 64.0f;

    float sigma1_sq = 0.0f, sigma2_sq = 0.0f, sigma12 = 0.0f;
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            float diff1 = s_orig[i * 8 + j] - mu1;
            float diff2 = s_rec[i * 8 + j] - mu2;
            sigma1_sq += diff1 * diff1;
            sigma2_sq += diff2 * diff2;
            sigma12 += diff1 * diff2;
        }
    }
    sigma1_sq /= 64.0f;
    sigma2_sq /= 64.0f;
    sigma12 /= 64.0f;

    float c1 = 1e-3f, c2 = 1e-2f;
    float ssim_val = (2 * mu1 * mu2 + c1) * (2 * sigma12 + c2) / ((mu1 * mu1 + mu2 * mu2 + c1) * (sigma1_sq + sigma2_sq + c2));

    if (tx == 0 && ty == 0) {
        ssim[bx * gridDim.y + by] = ssim_val;
    }
}
