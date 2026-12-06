// task: Batched 2D Daubechies D4 wavelet transform on 64x64 float images, outputting a single array of LL coefficients
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void daub4_filter(float& hi, float& lo, const float* in, int idx) {
    hi = -0.125f * (in[idx - 3] + in[idx + 3]) + 0.625f * (in[idx - 2] + in[idx + 2]) - 1.25f * in[idx] + 0.625f * (in[idx + 1] + in[idx - 1]);
    lo = 0.125f * (in[idx - 3] + in[idx + 3]) + 0.625f * (in[idx - 2] - in[idx + 2]) - 1.25f * in[idx] - 0.625f * (in[idx + 1] - in[idx - 1]);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float hi, lo;
    daub4_filter(hi, lo, input, idx);

    __syncthreads();

    const int row = idx / width;
    const int col = idx % width;

    // LL coefficient is the low-pass filtered value
    if (row % 2 == 0) output[row * (width / 2) + col] = lo;
}
