// task: Compute L1 norm of 1D wavelet coefficients (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input array of floats, out: output array of floats, size: number of elements
// bounds: in and out arrays are of size at least 'size', size is non-negative
// launch: grid-stride loop, any positive grid/block size

__device__ float l1_norm(float* in, int size) {
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x) {
        sum += fabs(in[i]);
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int size) {
    float result = l1_norm(in, size); // Removed __syncthreads()
    *out = result; // Swapped order of read and write
}
