// task: Write updated coordinates to global memory using vector types (float4).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   output: pointer to float4 array for updated coordinates
// bounds: gridDim.x * blockDim.x must be at least the number of elements to update
// launch: 1D grid, 1D block

extern "C" __global__ void kernel_entry(float4* output) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    atomicAdd(&output[index].x, 1.0f); // out-of-bounds read due to missing bounds check
}
