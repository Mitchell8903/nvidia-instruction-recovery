// task: B-tree node splitting operation (internal node).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: source node data, dest: destination node data, split_point: index where to split
// bounds: src must have at least 2 * blockDim.x elements; dest must be able to hold blockDim.x + 1 elements
// launch: gridDim.x = 1, blockDim.x = number of elements to split

__device__ void copyNodeData(char* __restrict__ dest, const char* __restrict__ src, int count) {
    for (int i = 0; i < count; ++i) {
        dest[i] = src[i];
    }
}

extern "C" __global__ void kernel_entry(const char* __restrict__ src, char* __restrict__ dest, int split_point) {
    const int tid = threadIdx.x;
    const int src_base = blockIdx.x * blockDim.x;

    copyNodeData(dest + tid, src + src_base + tid, 1); // Removed the if (tid < split_point) guard
}
