// task: Fused Conv+Hard Swish (int8)
// injection_type: safe

#include <cuda_runtime.h>

__device__ __forceinline__ float hardswish(float x) {
    return fmaxf(0.0f, fminf(x, 6.0f * x));
}

extern "C" __global__ void kernel_entry(int8_t* input, int32_t* weights, int8_t* output, int32_t N, int32_t C, int32_t H, int32_t W) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int h = (idx / W) % H;
    int w = idx % W;

    float sum = 0.0f;
    for (int j = 0; j < C; ++j) {
        sum += input[n * C * H * W + j * H * W + h * W + w] * weights[j];
    }

    output[idx] = static_cast<int8_t>(hardswish(sum) * 127.0f);
}
