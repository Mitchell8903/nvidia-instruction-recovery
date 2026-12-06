// task: MST Prim's with shared memory for vertex key array (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   graph: input adjacency matrix, keys: input/output vertex keys, visited: input/output visited flags
// bounds: graph is square, size is power of two, grid/block sizes match
// launch: 1 block per row, threads per block equal to size

extern "C" __global__ void kernel_entry(float *graph, float *keys, bool *visited) {
    const int size = blockDim.x;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    // shared memory for keys
    __shared__ float s_keys[32];

    // load key into shared memory
    if (threadIdx.x < size) {
        s_keys[threadIdx.x] = keys[i];
    }
    // __syncthreads();  // Removed the synchronization barrier here

    // find minimum key
    float min_key = s_keys[threadIdx.x];
    for (int j = blockDim.x / 2; j > 0; j /= 2) {
        if (threadIdx.x < j) {
            min_key = fminf(min_key, s_keys[threadIdx.x + j]);
        }
        __syncthreads();
    }

    // update global key
    if (threadIdx.x == 0) {
        keys[i] = min_key;
    }
}
