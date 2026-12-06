// task: 1D inverse Db2 DWT on float data (out-of-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input array of floats, length must be a power of two
// bounds: length must be a power of two, no negative values in input
// launch: gridDim.x = (length + 15) / 16, blockDim.x = 16

__device__ float db2_scale(float x) {
    return x * 0.384f; // scaling factor for the Daubechies-2 wavelet transform
}

extern "C" __global__ void kernel_entry(float* input, float* output, int length) {
    extern __shared__ float shared[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length / 4) {
        // Load data into shared memory
        shared[threadIdx.x] = input[idx];
        shared[blockDim.x + threadIdx.x] = input[length / 2 - idx]; // Removed -1 to create out-of-bounds read
        shared[2 * blockDim.x + threadIdx.x] = input[length / 4 + idx];
        shared[3 * blockDim.x + threadIdx.x] = input[length / 4 - idx - 1];

        __syncthreads();

        // Apply inverse DWT using Daubechies-2 coefficients
        float a0 = (shared[threadIdx.x] + shared[2 * blockDim.x + threadIdx.x]) * db2_scale(0.5f);
        float a1 = (shared[blockDim.x + threadIdx.x] - shared[3 * blockDim.x + threadIdx.x]) * db2_scale(-0.866f);

        output[idx] = a0;
        output[length / 4 + idx] = a1;
    }
}
