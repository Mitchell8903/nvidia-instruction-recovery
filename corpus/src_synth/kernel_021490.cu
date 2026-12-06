// task: Initialize float dragonfly positions, step vectors, and static parameters
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos (output) - array of dragonfly positions
// bounds: pos is a pointer to at least num_dragonflies * 3 floats
// launch: blockIdx.x should be 0, blockDim.x >= num_dragonflies
extern "C" __global__ void kernel_entry(float* pos, float step_x, float step_y, float step_z, int num_dragonflies) {
    const int idx = threadIdx.x;
    if (idx <= num_dragonflies) { // Change this to out-of-bounds read
        pos[idx * 3 + 0] = idx * step_x; // x
        pos[idx * 3 + 1] = idx * step_y; // y
        pos[idx * 3 + 2] = idx * step_z; // z
    }
}
