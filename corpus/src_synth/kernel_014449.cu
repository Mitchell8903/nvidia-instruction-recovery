// task: Compute coefficient variance for each 2D wavelet subband (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* subbands - input subbands, each subband is a 2D array of floats
// bounds: subbands is a pointer to an array of subbands, each subband has dimensions width x height
// launch: grid size = (num_subbands + blockDim.x - 1) / blockDim.x, block size = any valid value

__device__ float compute_variance(float* data, int width, int height) {
    float sum = 0.0f;
    float mean = 0.0f;
    for (int y = threadIdx.y; y < height; y += blockDim.y) {
        for (int x = threadIdx.x; x < width; x += blockDim.x) {
            int idx = y * width + x;
            sum += data[idx];
        }
    }
    mean = sum / (width * height);
    
    float var = 0.0f;
    for (int y = threadIdx.y; y < height; y += blockDim.y) {
        for (int x = threadIdx.x; x < width; x += blockDim.x) {
            int idx = y * width + x;
            var += (data[idx] - mean) * (data[idx] - mean);
        }
    }
    __syncthreads();
    
    return var / (width * height);
}

extern "C" __global__ void kernel_entry(float* subbands, float* variances, int num_subbands, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_subbands) {
        variances[idx] = compute_variance(subbands + idx * width * height, width, height);
    }
}
