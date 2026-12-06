// task: Spectral subtraction for noise reduction on float power spectrum
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   ps: input power spectrum (float), n: number of elements, threshold: float, output: subtracted power spectrum (float)
// bounds: ps and output are valid pointers to arrays of at least n elements; n > 0
// launch: gridDim.x * blockDim.x >= n

__device__ __forceinline__ float clamp(float value, float minVal, float maxVal) {
    return fmaxf(minVal, fminf(value, maxVal));
}

extern "C" __global__ void kernel_entry(const float* ps, const int* n, const float* threshold, float* output) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < (*n)) {
        float val = ps[tid];
        float thresh = threshold[0];
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        output[tid] = clamp(val - thresh, 0.0f, val);
    }
}
