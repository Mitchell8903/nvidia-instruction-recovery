// task: Update intensity function parameters for spatial point process (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_intensityParams - pointer to double array containing the intensity function parameters
// bounds: d_intensityParams has a minimum size of 2 elements
// launch: grid-stride loop over the number of intensity parameters

__device__ void updateIntensity(double *d_intensityParams) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ double shared_params[2];
    if (idx < 2) {
        shared_params[idx] = d_intensityParams[idx]; // Original guard
    }
    __syncthreads();

    // Example operation: update each parameter
    for (long long i = idx; i <= 2; i += blockDim.x * gridDim.x) { // Modified loop upper-bound
        shared_params[i] *= 1.05; // Increase each parameter by 5%
    }

    __syncthreads();
    if (idx < 2) {
        d_intensityParams[idx] = shared_params[idx];
    }
}

extern "C" __global__ void kernel_entry(double *d_intensityParams, long long numParams) {
    for (long long i = blockIdx.x; i < numParams; i += gridDim.x) {
        updateIntensity(&d_intensityParams[i]);
    }
}
