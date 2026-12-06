// task: Generate random ints and use them for gather operations on an input array.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data: pointer to input data array (int)
// bounds: in_data is not empty, grid size * block size <= maxThreadsPerBlock
// launch: any valid launch config for a 1D kernel

extern "C" __global__ void kernel_entry(const int* in_data, int* out_data, const unsigned char* indices) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        int value = in_data[indices[idx] + 1]; // Out-of-bounds read
        out_data[idx] = value;
    }
}
