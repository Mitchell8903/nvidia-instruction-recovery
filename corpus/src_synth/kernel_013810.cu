// task: Image quality assessment, float, calculating structural similarity index (SSIM) per block
// injection_type: safe

#include <cuda_runtime.h>

// args:   img1: input image 1, float pointer, read-only
// bounds: img1 is at least width*height elements in size
// launch: blockIdx.x corresponds to a row in the images

__device__ float calculateSSIM(float* img1, long long width, int x) {
    float mean1 = 0.0f;
    float var1 = 0.0f;
    for (int i = x; i < width; i += blockDim.x) {
        mean1 += img1[i];
        var1 += img1[i] * img1[i];
    }
    mean1 /= width;
    var1 = sqrt(var1 / width - mean1 * mean1);

    float cov = 0.0f;
    for (int i = x; i < width; i += blockDim.x) {
        cov += (img1[i] - mean1) * img1[i];
    }
    cov /= width;

    return 2.0f * cov / (var1 + var1);
}

extern "C" __global__ void kernel_entry(float* img1, long long width, float* ssim_results) {
    const int x = blockIdx.x;
    if (x >= width) return;

    __shared__ float shared[32];
    int tid = threadIdx.x % 32;
    int bid = threadIdx.x / 32;

    float local_result = calculateSSIM(img1, width, x);
    shared[tid] = local_result;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        ssim_results[blockIdx.x] = shared[0];
    }
}
