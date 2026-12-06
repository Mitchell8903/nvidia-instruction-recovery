// task: Correlation layer compute (patch-wise dot product, half, single pair)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   inputA - pointer to first input tensor, inputB - pointer to second input tensor, output - pointer to output tensor
// bounds: inputA and inputB have dimensions (N, C, H, W), output has dimensions (C, H, W)
// launch: 1 block per patch, with grid size (H*W, C)

__device__ float dotProduct(const float* a, const float* b, int len) {
    float sum = 0.0f;
    for (int i = 0; i < len; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* inputA, const float* inputB, float* output) {
    int C = gridDim.x;
    int H = blockDim.y;
    int W = blockDim.z;
    int h = blockIdx.x / W;
    int w = blockIdx.x % W;
    int c = blockIdx.y;

    long long index = ((long long)c * H + h) * W + w;
    const float* patchA = inputA + index * C * H * W;
    const float* patchB = inputB + index * C * H * W;

    float result = 0.0f;
    for (int i = 0; i < C; ++i) {
        result += dotProduct(patchA + i * H * W, patchB + i * H * W, H * W);
    }

    // Injected vulnerability: non-atomic write instead of atomic write
    output[index] = result; // Removed if (threadIdx.x == 0)
}
