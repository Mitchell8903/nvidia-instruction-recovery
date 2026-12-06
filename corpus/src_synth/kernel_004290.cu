// task: Graph partitioning: ghost cell exchange for distributed processing (float data)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input float data, size: number of elements, ghosts: number of ghost cells per element
// bounds: 0 <= idx < size + ghosts * 2
// launch: (size + ghosts * 2) / blockDim.x, 1

__device__ void exchange_ghosts(float* data, int size, int ghosts) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size || idx < 0) return;

    // Bounds check for ghost cells
    if (idx < ghosts) {
        int src_idx = size + idx;
        __syncthreads();
        data[idx] = data[src_idx];
    } else if (idx >= size + ghosts && idx < size + ghosts * 2) {
        int src_idx = idx - (size + ghosts);
        __syncthreads();
        data[idx] = data[src_idx];
    }
}

extern "C" __global__ void kernel_entry(float* data, int size, int ghosts) {
    exchange_ghosts(data, size, ghosts);
}
