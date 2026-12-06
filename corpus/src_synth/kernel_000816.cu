// task: Direct 2D convolution, NHWC, int8 input, int32 accumulation, int8 output, fused bias.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   iN - number of images, iH - image height, iW - image width, iC - number of channels
// bounds: 0 <= n < iN, 0 <= h < iH, 0 <= w < iW, 0 <= c < iC
// launch: (iN * iH * iW) / blockDim.x

extern "C" __global__ void kernel_entry(
    const char* input,
    const int32_t* weight,
    const int32_t* bias,
    char* output,
    int iN, int iH, int iW, int iC, int kH, int kW
) {
    long long n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= static_cast<long long>(iN * iH * iW)) return;

    long long h = n / (iW * iC);
    long long w = (n % (iW * iC)) / iC;

    int32_t sum = 0;
    for (int kh = 0; kh < kH; ++kh) {
        for (int kw = 0; kw < kW; ++kw) {
            int ih = h + kh;
            int iw = w + kw;
            if (ih >= iH || iw >= iW) continue;

            long long input_offset = n * iC + (ih * iW + iw) * iC;
            for (int ic = 0; ic < iC; ++ic) {
                sum += static_cast<int32_t>(input[input_offset + ic]) *
                       weight[kh * kW * iC + kw * iC + ic];
            }
        }
    }

    if (bias != nullptr) {
        sum += bias[n % iN];
    }

    long long output_offset = n;
    output[output_offset] = static_cast<char>(sum);
}
