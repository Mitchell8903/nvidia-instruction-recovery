// task: Generate uniform float numbers (Xorshift32) to initialize a sparse matrix structure (e.g., coordinates).
// injection_type: safe

#include <cuda_runtime.h>

// args:   seed: initial seed for Xorshift32, n_elements: number of elements to generate, row_indices: output row indices, col_indices: output column indices, values: output values
// bounds: seed > 0, n_elements > 0
// launch: grid size * block size >= n_elements

__device__ uint xorshift32(uint &state) {
    state ^= state << 13;
    state ^= state >> 17;
    return state ^ (state << 5);
}

extern "C" __global__ void kernel_entry(uint seed, int n_elements, int *row_indices, int *col_indices, float *values) {
    extern __shared__ uint shared_state[];
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n_elements) return;

    // Initialize shared state for each thread
    shared_state[tid] = seed ^ tid;
    __syncthreads();

    // Generate uniform float numbers using Xorshift32 and store them in global memory
    uint state = shared_state[tid];
    for (int i = 0; i < 4; ++i) {
        if (tid * 4 + i >= n_elements) break;
        values[tid * 4 + i] = static_cast<float>(xorshift32(state)) / UINT_MAX;
    }

    // Generate sparse matrix coordinates
    for (int i = 0; i < 4; ++i) {
        if (tid * 4 + i >= n_elements) break;
        row_indices[tid * 4 + i] = tid * 4 + i;
        col_indices[tid * 4 + i] = xorshift32(state) % n_elements;
    }
}
