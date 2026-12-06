// task: Compute PSNR between original and reconstructed 8x8 blocks (float, global memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   orig: pointer to the original 8x8 block (global float)
//         recon: pointer to the reconstructed 8x8 block (global float)
// bounds: Both blocks are 8x8 elements.
// launch: Grid stride loop, no assumptions about input values.

__device__ float calculate_psnr(float* orig, float* recon) {
    const int N = 8;
    long long sum_squares = 0;
    long long sum_differences = 0;

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float diff = orig[i * N + j] - recon[i * N + j];
            sum_squares += __float2int_rn(diff * diff);
            sum_differences += __float2int_rn(diff);
        }
    }

    float mse = static_cast<float>(sum_squares) / (N * N);
    if (mse == 0.0f) {
        return 100.0f;
    } else {
        float psnr = 10.0f * log10(255.0f * 255.0f / mse);
        return psnr;
    }
}

extern "C" __global__ void kernel_entry(float* orig, float* recon, float* psnr) {
    const int N = 8;
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N * N) {
        float psnr_val = calculate_psnr(&orig[idx], &recon[idx]);
        __syncthreads();

        // Write PSNR value to global memory
        if (threadIdx.x == 0 && blockIdx.x == 0) {
            psnr[0] = psnr_val;
        }
    }
}
