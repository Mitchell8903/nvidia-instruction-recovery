// task: Cooperative group broadcast of a scalar to all threads in a block
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   value - scalar value to broadcast
// bounds: none
// launch: 1D grid with arbitrary block size
extern "C" __global__ void kernel_entry(float* out, float value) {
    int tid = threadIdx.x;
    *out = value; // Removed atomicity and synchronization
}
