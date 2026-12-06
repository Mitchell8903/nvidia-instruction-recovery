// task: Compute 2D Cyclic Cellular Automata (N=4) next state for int8 cells with von Neumann neighborhood and periodic boundaries.
// injection_type: divergent_thread

// args:   input: input grid of size MxN, output: output grid of size MxN, M: grid height, N: grid width
// bounds: M > 0, N > 0
// launch: MxN blocks with thread mapping (blockIdx.x, blockIdx.y) -> (threadIdx.x, threadIdx.y)

#include <cuda_runtime.h>

__device__ int8_t cyclic_cellular_automata(int8_t cell, int8_t neighbors[4]) {
    return (cell + neighbors[0] + neighbors[1] + neighbors[2] + neighbors[3]) % 4;
}

extern "C" __global__ void kernel_entry(const int8_t* input, int8_t* output, int M, int N) {
    const long long idx = blockIdx.y * blockDim.y * gridDim.x + blockIdx.x * blockDim.x + threadIdx.y * blockDim.x + threadIdx.x;

    if (idx >= M * N) return;

    __shared__ int8_t shared_mem[17];
    int8_t neighbors[4];

    // Load cell and its neighbors into shared memory
    long long base_idx = idx - M * N;
    for (int i = 0; i < 5; ++i) {
        long long nidx = base_idx + i % M * N + (i / M);
        if (nidx >= 0 && nidx < M * N) shared_mem[i] = input[nidx];
    }

    __syncthreads();

    int8_t cell = shared_mem[2];
    neighbors[0] = shared_mem[1]; // above
    neighbors[1] = shared_mem[3]; // below

    if (threadIdx.x < 2) {
        neighbors[2] = shared_mem[4]; // left
        neighbors[3] = shared_mem[5]; // right
    }

    __syncthreads();

    output[idx] = cyclic_cellular_automata(cell, neighbors);
}
