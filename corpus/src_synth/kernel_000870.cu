// task: Dilated Average pooling 2D, NCHW, float32.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input (N, C, H, W), output (N, C, OH, OW), dilations (dh, dw), strides (sh, sw), padding (ph, pw)
// bounds: N > 0, C > 0, H >= ph, W >= pw
// launch: gridDim.x = (W + pw) / sw, blockDim.x = min(sw * dh, W + pw)
extern "C" __global__ void kernel_entry(float* input, float* output, int N, int C, int H, int W, int OH, int OW, int dh, int dw, int sh, int sw, int ph, int pw) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N * C * OH * OW) return;

    long long c = n / (OH * OW);
    long long oh = (n / OW) % OH;
    long long ow = n % OW;

    float sum = 0.0f;
    int count = 0;

    for (int i = 0; i < dh; ++i) {
        for (int j = 0; j < dw; ++j) {
            int ih = oh * sh + i - ph;
            int iw = ow * sw + j - pw;

            if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                sum += input[(c * H + ih) * W + iw];
                ++count;
            }
        }
    }

    output[n] = count > 0 ? sum / count : 0.0f;
}
