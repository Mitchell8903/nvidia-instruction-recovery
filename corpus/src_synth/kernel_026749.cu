// task: Binarize 8x8 float difference matrix based on global mean of differences for dHash
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to input float difference matrix (2D)
// bounds: input is an 8x8 float matrix
// launch: grid size (1,1), block size (8,8)

__device__ float get_global_mean(float* input) {
    __shared__ float shared[64];
    int tid = threadIdx.x + threadIdx.y * 8;
    shared[tid] = input[tid];
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s)
            shared[tid] += shared[tid + s];
        __syncthreads();
    }
    return shared[0] / 64.0f;
}

extern "C" __global__ void kernel_entry(float* input, char* output) {
    int tid = threadIdx.x + threadIdx.y * 8;
    float global_mean = get_global_mean(input);
    
    if (tid < 64) {
        float diff = input[tid] - global_mean;
        if (diff > 0.0f) { // Introduce divergence
            output[tid / 8] |= 1 << (7 - (tid % 8));
        }
        __syncthreads(); // Barrier inside the branch
    }
}
