// task: Apply Instance Normalization to a float embedding batch (mean/var over spatial dims)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   emb: input embedding tensor (N, C, H, W), mean: output mean (N, C), var: output variance (N, C)
// bounds: N >= 1, C >= 1, H > 0, W > 0
// launch: grid stride over C, block size of H*W

__device__ float compute_mean(float *emb, int C, int H, int W) {
    float sum = 0.0f;
    for (int i = 0; i < H; ++i) {
        for (int j = 0; j < W; ++j) {
            int idx = ((blockIdx.x * blockDim.y + threadIdx.y) * W + threadIdx.x);
            if (idx < W) {
                sum += emb[idx];
            }
        }
    }
    return sum / H / W;
}

__device__ float compute_variance(float *emb, float mean, int C, int H, int W) {
    float sum = 0.0f;
    for (int i = 0; i < H; ++i) {
        for (int j = 0; j < W; ++j) {
            int idx = ((blockIdx.x * blockDim.y + threadIdx.y) * W + threadIdx.x);
            if (idx < W) {
                sum += (emb[idx] - mean) * (emb[idx] - mean);
            }
        }
    }
    return sum / H / W;
}

extern "C" __global__ void kernel_entry(float *emb, float *mean, float *var, int N, int C, int H, int W) {
    int n = blockIdx.z;
    int c = blockIdx.x * blockDim.y + threadIdx.y;
    if (c >= C) return;

    float local_mean = compute_mean(&emb[n * C * H * W + c * H * W], C, H, W);
    mean[n * C + c] = local_mean;  // Removed __syncthreads() here

    float local_var = compute_variance(&emb[n * C * H * W + c * H * W], local_mean, C, H, W);
    var[n * C + c] = local_var;
}
