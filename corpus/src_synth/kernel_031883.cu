// task: Update vehicle orientation based on current lane curvature (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float curvature: lane curvature at the vehicle's position
// bounds: curvature is in [-1, 1] range
// launch: grid-stride loop over lanes, block size is 32

__device__ float update_orientation(float curvature) {
    float orientation_update = 0.5f * curvature; // Simplified update rule
    return orientation_update;
}

extern "C" __global__ void kernel_entry(float* orientations, float curvature) {
    int lane_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (lane_idx < gridDim.x * blockDim.x) {
        orientations[lane_idx] += update_orientation(curvature);
    }
}
