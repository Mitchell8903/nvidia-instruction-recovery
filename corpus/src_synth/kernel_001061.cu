// task: Permute and transpose for a 5D tensor, float32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to the input 5D tensor of size (N, C, D, H, W)
// bounds: N > 0, C > 0, D > 0, H > 0, W > 0
// launch: grid-stride loop over output tensor elements
extern "C" __global__ void kernel_entry(float* output, const float* input, int N, int C, int D, int H, int W) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D * H * W) return;

    int n = idx / (C * D * H * W);
    idx -= n * C * D * H * W;

    int c = idx / (D * H * W);
    idx -= c * D * H * W;

    int d = idx / (H * W);
    idx -= d * H * W;

    int h = idx / W;
    int w = idx % W;

    long long out_idx = n * (W * H * D * C) + c * (W * H * D) + d * (W * H) + h * W + w;
    output[out_idx] = input[idx]; // OOB WRITE HERE
}
