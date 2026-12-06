// task: Generate path continuation rays for each active path (float).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_paths, float* d_directions, float* d_new_paths, int num_paths) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    //if (tid >= num_paths) return;  // Removed bounds check

    float path = d_paths[tid];
    float direction = d_directions[tid];

    // Perform path continuation
    float new_path = path + direction;

    d_new_paths[tid] = new_path;  // Out-of-bounds write here
}
