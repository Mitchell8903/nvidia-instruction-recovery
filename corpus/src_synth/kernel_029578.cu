// task: Store boolean flags (bool) for each vertex indicating selection
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char* selection_flags, // [out] boolean flags for each vertex
    int num_vertices        // [in] number of vertices
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_vertices) return;

    selection_flags[tid + 1] = 0; // Out-of-bounds write
}
