// task: Embed watermark into 16x16 DCT coefficients for `float` images using warp-level synchronization.
// injection_type: safe

#include <cuda_runtime.h>

#define WATERMARK "CUDA"
#define WATERSIZE 4

__device__ float get_watermark(int idx) {
    const char *wm = WATERMARK;
    return (idx < WATERSIZE) ? static_cast<float>(wm[idx] - 'A') : 0.0f;
}

extern "C" __global__ void kernel_entry(float *dct, int width, int height) {
    const int tid = threadIdx.x;
    const int wid = blockIdx.x * blockDim.x + threadIdx.x;
    const int hei = blockIdx.y * blockDim.y + threadIdx.y;

    if (wid >= width || hei >= height) return;

    const long long idx = static_cast<long long>(hei) * width + wid;
    float *row = &dct[idx];

    __shared__ float s_dct[16];
    s_dct[tid] = row[tid];
    __syncthreads();

    if (tid < 4) {
        int wm_idx = tid % WATERSIZE;
        s_dct[tid] += get_watermark(wm_idx);
    }

    __syncthreads();
    row[tid] = s_dct[tid];
}
