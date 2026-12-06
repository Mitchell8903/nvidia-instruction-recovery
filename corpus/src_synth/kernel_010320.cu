// task: Sum MC payoffs using a shared memory tree reduction (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* payoffs: pointer to the array of payoffs
// bounds: num_payoffs > 0, num_payoffs is power of 2
// launch: gridDim.x * blockDim.x == num_payoffs

__device__ __forceinline__
float reduce_tree(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(float* payoffs, int num_payoffs) {
    extern __shared__ float sdata[];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < num_payoffs) {
        sdata[tid] = payoffs[i];
    } else {
        sdata[tid] = 0.0f; // Initialize unused elements to zero
    }
    // __syncthreads(); // Removed the synchronization barrier

    // Tree reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = reduce_tree(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        payoffs[blockIdx.x] = sdata[0];
    }
}
