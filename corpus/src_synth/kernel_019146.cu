// task: Compute weighted average for b-vector (Gaussian weights, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: pointer to input data array of floats
//         weights:  pointer to weight data array of floats
//         output:   pointer to output array of floats
//         n:        number of elements in the vector
// bounds: n > 0, valid pointers for all arguments
// launch: grid stride loop, each block processes a subset of the input

extern "C" __global__ void kernel_entry(const float* input_data, const float* weights, float* output, int n) {
    __shared__ float shared_input[256];
    __shared__ float shared_weights[256];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx <= n) {  // OUT-OF-BOUNDS READ: change '<' to '<='
        shared_input[threadIdx.x] = input_data[idx];  // OUT-OF-BOUNDS READ: shift index by +1
        shared_weights[threadIdx.x] = weights[idx];   // OUT-OF-BOUNDS READ: shift index by +1
    } else {
        shared_input[threadIdx.x] = 0.0f;
        shared_weights[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    float sum = 0.0f;
    for (int i = threadIdx.x; i < blockDim.x; ++i) {
        sum += shared_input[i] * shared_weights[i];
    }

    __shared__ float block_sums[32];
    int tid = threadIdx.x % warpSize;
    if (tid == 0) {
        block_sums[tid] = sum;
    } else {
        block_sums[tid] = 0.0f;
    }
    for (int s = warpSize / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            block_sums[tid] += block_sums[tid + s];
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        output[blockIdx.x] = block_sums[0];
    }
}
