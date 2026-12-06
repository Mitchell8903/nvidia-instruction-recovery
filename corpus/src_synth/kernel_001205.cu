// task: Max pooling 2D, NCHW, float32, handling padded regions as -infinity.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int N, int C, int H_in, int W_in, int H_out, int W_out, int pad) {
    const int n = blockIdx.x;
    const int c = blockIdx.y;
    const int h = threadIdx.z * blockDim.z + threadIdx.y;
    const int w = threadIdx.x;

    if (h >= H_out || w >= W_out) return;

    float max_val = -1.0e38f; // -infinity

    for (int i = 0; i < 2; ++i) {
        int h_in = 2 * h + i - pad;
        if (h_in >= H_in || h_in < 0) continue;

        for (int j = 0; j < 2; ++j) {
            int w_in = 2 * w + j - pad;
            if (w_in >= W_in || w_in < 0) continue;

            float val = input[n * C * H_in * W_in + c * H_in * W_in + h_in * W_in + w_in];
            max_val = fmaxf(max_val, val);
        }
    }

    output[n * C * H_out * W_out + c * H_out * W_out + h * W_out + w] = max_val;
}
