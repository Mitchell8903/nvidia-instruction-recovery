// task: Average pooling 3D, NCDHW, float32.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: Input tensor of shape (N, C, D, H, W)
// bounds: N > 0, C > 0, D > 0, H > 0, W > 0
// launch: grid = (N * C), block = (D / stride_d + 1, H / stride_h + 1, W / stride_w + 1)

__device__ float average_pooling(float* input, int n, int c, int d, int h, int w, int stride_d, int stride_h, int stride_w, int idx) {
    int batch = idx / (c * d);
    int channel = (idx % (c * d)) / d;
    int depth = (idx % (c * d)) % d;

    float sum = 0.0f;
    int count = 0;

    for (int dd = depth; dd < depth + stride_d && dd < d; ++dd) {
        for (int hh = 0; hh < stride_h && hh < h; ++hh) {
            for (int ww = 0; ww < stride_w && ww < w; ++ww, ++count) {
                sum += input[(batch * c + channel) * d * h * w + dd * h * w + hh * w + ww];
            }
        }
    }

    return count > 0 ? sum / count : 0.0f;
}

extern "C" __global__ void kernel_entry(float* output, float* input, int n, int c, int d, int h, int w, int stride_d, int stride_h, int stride_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n * c * (d / stride_d + 1) * (h / stride_h + 1) * (w / stride_w + 1)) {
        output[idx] = average_pooling(input, n, c, d, h, w, stride_d, stride_h, stride_w, idx);
    }
}
