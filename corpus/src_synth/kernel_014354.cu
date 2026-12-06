// task: Global soft thresholding of 2D wavelet coefficients (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input 2D array, out: output 2D array, thresh: threshold value
// bounds: in and out must have the same dimensions (MxN)
// launch: M blocks of N threads

__device__ float soft_threshold(float x, float thresh) {
    if (x > thresh) return x - thresh;
    if (x < -thresh) return x + thresh;
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* in, float* out, float thresh, int M, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + blockIdx.y * blockDim.y * blockDim.x * M;
    
    if (idx < M * N) {
        // Injected WAW data race vulnerability
        atomicExch(&out[idx], soft_threshold(in[idx], thresh));
    }
}
