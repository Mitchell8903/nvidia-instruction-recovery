// task: Update camera parameters (delta_camera, float) using S * delta_camera = rhs_camera.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* rhs_camera, float S, float* delta_camera) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1) { // Assuming there's only one element for simplicity
        delta_camera[0] = rhs_camera[0] * S; // Removed atomic guard
    }
}
