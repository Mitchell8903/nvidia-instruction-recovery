// task: Im2Col transformation for 3D convolution, float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ inline void im2col(float* out, const float* in, int nbatch, int nin, int height, int width, int ksize, int stride) {
    const int h_out = (height - ksize) / stride + 1;
    const int w_out = (width - ksize) / stride + 1;
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nbatch * nin * h_out * w_out * ksize * ksize) {
        long long b = idx / (nin * h_out * w_out * ksize * ksize);
        long long c = (idx / (h_out * w_out * ksize * ksize)) % nin;
        long long ph = (idx / (w_out * ksize * ksize)) % h_out;
        long long pw = (idx / ksize * ksize) % w_out;
        long long kh = idx % ksize;
        long long kw = idx % ksize;

        long long ih_in = ph * stride + kh;
        long long iw_in = pw * stride + kw;

        if (ih_in >= 0 && ih_in < height && iw_in >= 0 && iw_in < width) {
            out[idx] = in[(b * nin + c) * height * width + ih_in * width + iw_in];
        } else {
            out[idx] = 0.0f;
        }
    }
}

extern "C" __global__ void kernel_entry(float* out, const float* in, int nbatch, int nin, int height, int width, int ksize, int stride) {
    im2col(out, in, nbatch, nin, height, width, ksize, stride);
}
