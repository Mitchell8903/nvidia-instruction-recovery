// task: Boruvka's MST component relabeling (int component IDs)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   grid_size - number of elements in the input array
// bounds: grid_size is a positive integer
// launch: dynamic shared memory size to be at least sizeof(int) * grid_size
extern "C" __global__ void kernel_entry(
    int* components,
    int grid_size
) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    // Load the component ID for the current element
    int comp_id = components[idx];

    // Find the root component of the current element
    while (components[comp_id] != comp_id) {
        comp_id = components[comp_id];
    }

    // Relabel the component ID to the root component
    if (threadIdx.x < 16) { __syncthreads(); }
    components[idx] = comp_id;
}
