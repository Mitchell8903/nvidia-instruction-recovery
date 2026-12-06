// task: Channel-wise concatenation of 4D tensors
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A (input tensor 1), B (input tensor 2), C (output tensor)
// bounds: A and B are 4D tensors with dimensions (N, C1, H, W) and (N, C2, H, W), respectively. C is (N, C1+C2, H, W).
// launch: Grid: (N * H * W), Block: (C1 + C2)

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int N, int C1, int C2, int H, int W) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * H * W) return;

    int n = idx / (H * W);
    int h = (idx % (H * W)) / W;
    int w = idx % W;

    // Copy from A
    for (int c = 0; c < C1; ++c) {
        long long src_idx = (n * C1 + c) * H * W + h * W + w;
        long long dst_idx = n * (C1 + C2) * H * W + (c * H * W + h * W + w);
        if (src_idx < N * C1 * H * W && dst_idx < N * (C1 + C2) * H * W) {
            // Non-atomic write instead of atomicAdd
            C[dst_idx] = A[src_idx];
        }
    }

    // Copy from B
    for (int c = 0; c < C2; ++c) {
        long long src_idx = ((n * C1 + C1) + c) * H * W + h * W + w;
        long long dst_idx = n * (C1 + C2) * H * W + ((C1 + c) * H * W + h * W + w);
        if (src_idx < N * (C1 + C2) * H * W && dst_idx < N * (C1 + C2) * H * W) {
            // Non-atomic write instead of atomicAdd
            C[dst_idx] = B[src_idx];
        }
    }

    __syncthreads();
}
