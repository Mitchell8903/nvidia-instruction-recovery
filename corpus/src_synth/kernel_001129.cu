// task: Global mean reduction over channels (NCHW), float32.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   N - number of images, C - number of channels, H - height, W - width
// bounds: N > 0, C > 0, H > 0, W > 0
// launch: (N * C) / blockDim.x threads in a grid

extern "C" __global__ void kernel_entry(const float* input, float* output, int N, int C, int H, int W) {
    const long long n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N * C) return;

    float sum = 0.0f;
    for (int i = 0; i < H * W; ++i) {
        sum += input[n * H * W + i];
    }
    output[n] = sum / (H * W); // out-of-bounds write here: output[n+1]
}
