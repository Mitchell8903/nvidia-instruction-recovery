// task: Average pooling, 3x3 kernel, stride 1, float, NCHW
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int N, int C, int H, int W) {
    const int c = blockIdx.x;
    const int h = blockIdx.y * 3 + threadIdx.y;
    const int w = blockIdx.z * 3 + threadIdx.z;

    if (c < C && h < H && w < W) {
        float sum = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                const int hh = h + i;
                const int ww = w + j;
                if (hh >= 0 && hh < H && ww >= 0 && ww < W) {
                    sum += input[(c * H + hh) * W + ww];
                }
            }
        }
        output[c * H + h] = sum / 9.0f; // OOB write here
    }
}
