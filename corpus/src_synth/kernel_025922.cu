// task: Generate uniform floats for sampling from a piecewise linear CDF.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pdf: pointer to input PDF values (float), 
//         cdf: output CDF values (float)
// bounds: pdf length is n + 1, where n is the number of bins
// launch: grid-stride loop, uniform block size
extern "C" __global__ void kernel_entry(float* pdf, float* cdf) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = pdf[0]; // number of bins

    if (idx < n + 1) {
        if (idx == 0) {
            cdf[idx] = 0.0f;
        } else if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads();
        }
        cdf[idx] = cdf[idx - 1] + pdf[idx];
    }
}
