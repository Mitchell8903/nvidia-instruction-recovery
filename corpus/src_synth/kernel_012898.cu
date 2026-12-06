// task: 2D Convolution (direct, NCHW, K spatial 1x1, stride 1, pad 0) for float
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float clamp(float value, float minVal, float maxVal) {
    return fmaxf(fminf(value, maxVal), minVal);
}

extern "C" __global__ void kernel_entry(
    const float* input,
    const float* filter,
    float* output,
    int n,
    int c,
    int h,
    int w
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * c * h * w) {
        int oc = idx / (h * w);
        int ic = (idx % (h * w)) / w;
        int ih = idx % h;
        int iw = idx % w;

        float sum = 0.0f;
        for (int kh = 0; kh < 1; ++kh) {
            for (int kw = 0; kw < 1; ++kw) {
                int inh = ih + kh;
                int inw = iw + kw;
                if (inh >= 0 && inh < h && inw >= 0 && inw < w) {
                    sum += input[(ic * h + inh) * w + inw] * filter[kh * w + kw];
                }
            }
        }

        output[idx] = clamp(sum, -1.0f, 1.0f);
    }
}
