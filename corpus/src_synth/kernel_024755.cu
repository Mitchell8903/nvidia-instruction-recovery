// task: Perform robust regression M-estimator update step for float.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* data - input data array of size N
// bounds: N >= 1, data is a valid pointer on device
// launch: grid-stride loop over N elements

__device__ float mad(float x, float y) {
    return fmaxf(x - y, y - x);
}

extern "C" __global__ void kernel_entry(float* data, int N, float alpha, float beta) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) {
        return;
    }

    float val = data[idx];
    float residual = mad(val, alpha);  // Removed __syncthreads()
    __syncthreads();  // Added here instead
    data[idx] = max(0.0f, min(beta, residual));
}
