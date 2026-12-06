// task: Evaluate BSSRDF for a specific point (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p - point coordinates, bsdf - BSDF coefficients
// bounds: None
// launch: Any grid/block size

extern "C" __global__ void kernel_entry(float *p, float *bsdf) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Removed the if (idx < 1) guard to allow multiple threads to write to bsdf[0]
    bsdf[0] = p[0]; // Write without atomicity
    bsdf[1] = p[1];
    bsdf[2] = p[2];
}
