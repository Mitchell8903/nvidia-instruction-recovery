// task: Evaluate log-likelihood for a Bayesian image segmentation model (float, per-pixel likelihood)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   llike: output array to store log-likelihoods, float* 
//        nPix: number of pixels, int
//        imgData: input image data, float*
//        segData: segmentation data, int*
// bounds: nPix > 0
// launch: grid-stride loop, block size up to 256 threads

__device__ float logSoftmax(float x) {
    float maxVal = x;
    for (int i = 1; i < 3; ++i) {
        if (x + i > maxVal) {
            maxVal = x + i;
        }
    }
    float sumExp = expf(x - maxVal);
    for (int i = 1; i < 3; ++i) {
        sumExp += expf(x + i - maxVal);
    }
    return logf(sumExp) + maxVal;
}

extern "C" __global__ void kernel_entry(float* llike, int nPix, const float* imgData, const int* segData) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nPix) return;

    int label = segData[idx];
    float pxValue = imgData[idx];

    // Injecting WAW race by replacing atomicAdd with a plain write
    llike[idx] = -logSoftmax(-pxValue * (label == 0 ? 1.0f : -1.0f));
}
