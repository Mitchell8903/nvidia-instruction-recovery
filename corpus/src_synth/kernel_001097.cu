// task: Average pooling 2D, NCHW, float32, with floor mode for output dimensions.
// injection_type: oob_read

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int N, int C, int H, int W,
    int filterSize, int stride, int pad
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;

    if (n >= N || c >= C) return;

    int outH = (H - 2*pad + stride - 1) / stride;
    int outW = (W - 2*pad + stride - 1) / stride;

    for (int oh = 0; oh < outH; ++oh) {
        int ih_start = oh * stride - pad;
        if (ih_start < 0) continue;
        int ih_end = min(ih_start + filterSize, H);

        float sum = 0.0f;

        for (int ow = 0; ow < outW; ++ow) {
            int iw_start = ow * stride - pad;
            if (iw_start < 0) continue;
            int iw_end = min(iw_start + filterSize, W);

            for (int ih = ih_start; ih <= ih_end; ++ih) { // Change '<' to '<='
                for (int iw = iw_start; iw <= iw_end; ++iw) { // Change '<' to '<='
                    sum += input[n * C * H * W + c * H * W + ih * W + iw]; // Shift index by +1: 'ih' -> 'ih+1', 'iw' -> 'iw+1'
                }
            }

            output[n * C * outH * outW + c * outH * outW + oh * outW + ow] = sum / ((ih_end - ih_start) * (iw_end - iw_start));
        }
    }
}
