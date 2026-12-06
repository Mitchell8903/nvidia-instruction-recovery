// task: Generate triangle strips from an indexed triangle list (uint indices, greedy approach)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   indices - uint pointer to indexed triangle list; n_indices - number of indices
// bounds: indices array must be valid for 0 <= i < n_indices
// launch: grid size should ideally be (n_indices + 255) / 256, block size should be 256

__device__ uint get_triangle_index(uint* indices, int i) {
    return indices[i];
}

extern "C" __global__ void kernel_entry(uint* indices, int n_indices, uint* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_indices - 1) return;

    uint i0 = get_triangle_index(indices, idx);
    uint i1 = get_triangle_index(indices, idx + 1);

    if (i0 != i1) {
        output[idx] = i0; // WAW data race here
        output[idx] = i1; // WAW data race here
    }
}
