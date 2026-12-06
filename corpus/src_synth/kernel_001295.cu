// task: Element-wise sigmoid activation for GRU update gate output (z_t = sigmoid(affine_z)) for half.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   affine_z: pointer to input array, z_t: pointer to output array, size: size of arrays
// bounds: size > 0
// launch: grid-stride loop, shared memory not used

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(float* affine_z, float* z_t, long long size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        z_t[idx] = sigmoid(affine_z[idx]);  // Removed __syncthreads()
    }
}
