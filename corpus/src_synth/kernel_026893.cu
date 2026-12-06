// task: Extract 8x8 LH subband from Haar wavelet coefficients (2 levels deep) and compute variance for wHash
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data: input Haar wavelet coefficients, float*; width: input image width, int; height: input image height, int; output_variance: output variance, float*
// bounds: width and height must be powers of 2, at least 16x16
// launch: gridDim.x = (width + 7) / 8, blockDim.x = 8; gridDim.y = (height + 7) / 8, blockDim.y = 8

__device__ float compute_variance(float* data, int width, int height) {
    float sum = 0.0f;
    float mean = 0.0f;
    
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            sum += data[y * width + x];
        }
    }
    
    mean = sum / (width * height);
    
    float variance = 0.0f;
    
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float diff = data[y * width + x] - mean;
            variance += diff * diff;
        }
    }
    
    return variance / (width * height);
}

extern "C" __global__ void kernel_entry(float* in_data, int width, int height, float* output_variance) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (idx < width / 4 && idy < height / 4) {
        int lh_offset = (idy * width + idx) * 16 + 8 * width + 4; // offset to the LH subband
        float variance = compute_variance(in_data + lh_offset, 8, 8);
        output_variance[idy * width / 4 + idx] = variance;
    }
}
