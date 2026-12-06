// task: JFA propagation for irregular grid, remapping grid indices (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input data array
//         remap: remapping table array
//         output: output data array
// bounds: data and remap must be large enough to handle all indices, output is at least as large as data
// launch: grid-stride loop over data size

__device__ float applyRemap(float value, float* remap) {
    // Simple identity remap for demonstration; replace with actual logic
    return remap[int(value)];
}

extern "C" __global__ void kernel_entry(float* data, float* remap, float* output, int dataSize) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= dataSize) { // Out-of-bounds READ vulnerability here
        output[idx] = applyRemap(data[idx], remap);
    }
}
