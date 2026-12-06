// task: Batched 2D Haar wavelet transform on 64x64 float images, storing all subbands as separate arrays
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void haarc(float *data, int width, int height) {
    for (int stride = width; stride > 1; stride /= 2) {
        __syncthreads();
        if (blockIdx.x * blockDim.x + threadIdx.x < stride / 2) {
            float low = data[blockIdx.x * blockDim.x * 2 * stride + threadIdx.x];
            float high = data[blockIdx.x * blockDim.x * 2 * stride + threadIdx.x + stride];
            data[blockIdx.x * blockDim.x * stride + threadIdx.x] = (low + high) / 2.0f;
            data[blockIdx.x * blockDim.x * stride + threadIdx.x + stride / 2] = (high - low) / 2.0f;
        }
    }
}

extern "C" __global__ void kernel_entry(float *input, float *ll, float *lh, float *hl, float *hh, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;

    float val = input[idx];
    ll[y * width + x] = val; // Out-of-bounds write here
    lh[y * width + x] = 0.0f;
    hl[y * width + x] = 0.0f;
    hh[y * width + x] = 0.0f;

    for (int s = 2; s <= width && s <= height; s *= 2) {
        haarc(&ll[y * width + x], s, 1);
        haarc(&lh[y * width + x], s, 1);
        haarc(&hl[y * width + x], s, 1);
        haarc(&hh[y * width + x], s, 1);

        if (x >= s) {
            float low = ll[y * width + x];
            float high = hh[y * width + x];
            ll[y * width + x] = (low + high) / 2.0f;
            lh[y * width + x] = (high - low) / 2.0f;
        }
    }
}
