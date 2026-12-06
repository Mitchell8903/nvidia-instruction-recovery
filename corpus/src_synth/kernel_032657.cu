// task: Graph pooling layer (float, max pooling, shared memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input features [N * D], output: output features [M * D], N: number of vertices, M: number of nodes after pooling, D: feature dimension
// bounds: input is a valid array, output has enough space for the result, N and M are positive integers, D is a positive integer
// launch: gridDim.x = ceil(M / blockDim.x), blockDim.x <= M

__device__ float max_pool(float a, float b) {
    return fmaxf(a, b);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int N, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) {
        return;
    }

    extern __shared__ float shared[];
    shared[threadIdx.x] = -INFINITY; // Initialize to negative infinity
    __syncthreads();

    for (int d = 0; d < D; ++d) {
        const int input_idx = idx * D + d;
        shared[threadIdx.x] = max_pool(shared[threadIdx.x], input[input_idx]);
    }

    if (threadIdx.x == 0) {
        output[blockIdx.x * D] = shared[0];
    }
}
