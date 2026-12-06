// task: Select diverse float individuals based on phenotype distances.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float distance(float a, float b) {
    return fabsf(a - b);
}

extern "C" __global__ void kernel_entry(char* output, const char* input, int N, int K, float threshold) {
    extern __shared__ float shared[];
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Initialize shared memory
    shared[threadIdx.x] = distance(input[idx], input[K]);
    __syncthreads();

    // Grid-stride loop to find the K-th smallest distance
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride && shared[threadIdx.x] > shared[threadIdx.x + stride]) {
            float tmp = shared[threadIdx.x];
            shared[threadIdx.x] = shared[threadIdx.x + stride];
            shared[threadIdx.x + stride] = tmp;
        }
        __syncthreads();

        // Introduce barrier divergence
        if (threadIdx.x < N/2) { __syncthreads(); }
    }

    // Write the K-th smallest distance to output
    if (threadIdx.x == 0) {
        output[idx] = shared[0] < threshold ? 1 : 0;
    }
}
