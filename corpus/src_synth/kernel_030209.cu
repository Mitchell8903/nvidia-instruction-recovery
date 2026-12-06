// task: Initialize a global list of faces with a predefined capacity (int)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* faces, int capacity) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= capacity) { // Change to allow out-of-bounds access
        faces[idx] = 0; // Initialize each face to 0
    }
}
