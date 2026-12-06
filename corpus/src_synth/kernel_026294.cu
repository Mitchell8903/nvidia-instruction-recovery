// task: Evaluate log-likelihood for a Bayesian image super-resolution model (float, pixel-wise likelihood)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   img: input image data, likelihoods: output log-likelihoods, scale: upscale factor
// bounds: img is width*height, likelihoods is scale*width*scale*height
// launch: (width/blockSize.x+1) * (height/blockSize.y+1)
extern "C" __global__ void kernel_entry(float* img, float* likelihoods, int width, int height, int scale) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    const int inIdx = idy * width + idx;
    float sumLogLikelihoods = 0.0f;

    for (int i = 0; i < scale; ++i) {
        for (int j = 0; j < scale; ++j) {
            const int outIdx = (idy * scale + i) * (width * scale) + (idx * scale + j);
            likelihoods[outIdx] = img[inIdx]; // OOB write: change this line
            sumLogLikelihoods += img[inIdx];
        }
    }

    __shared__ float sharedSum[16]; // Assuming block size is 16x16
    int tid = threadIdx.x;
    sharedSum[tid] = sumLogLikelihoods;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) sharedSum[tid] += sharedSum[tid + s];
    }

    __syncthreads();
    if (tid == 0) likelihoods[inIdx * scale * scale] = sharedSum[0];
}
