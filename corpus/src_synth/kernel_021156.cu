// task: Convert a 1D index to 3D grid coordinates (int, int3)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   idx - linear index into a 3D array
// bounds: idx must be in [0, width * height * depth)
// launch: none

extern "C" __global__ void kernel_entry(int idx, int width, int height, int depth, int3* out) {
    // Calculate 3D coordinates
    int z = idx / (width * height);
    int y = (idx - z * width * height) / width;
    int x = idx % width;

    // Store the result in shared memory
    __shared__ int3 shared_out[1];
    shared_out[0].x = x;
    shared_out[0].y = y;
    shared_out[0].z = z;

    // Synchronize threads before reading from shared memory
    __syncthreads();

    // Write the result to global memory with out-of-bounds write
    out[threadIdx.x + 1] = shared_out[0];  // Shifted by +1
}
