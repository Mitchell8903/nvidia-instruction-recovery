// task: Initialize particle positions (float4) for 4D problems from global memory.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos_out: output array of float4 to store particle positions
// bounds: pos_out is large enough to hold all particles, grid and block sizes are positive
// launch: gridDim.x * blockDim.x == number of particles
extern "C" __global__ void kernel_entry(float4* pos_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check removed
    // if (idx >= gridDim.x * blockDim.x) {
    //     return;
    // }

    // Initialize particle position (example initialization)
    pos_out[idx] = make_float4((float)idx, (float)(idx+1), (float)(idx+2), (float)(idx+3));
}
