// task: Simulate capillary action in a narrow tube (float, fluid interface curvature update)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   h: height of the tube [float], r: radius of the tube [float], dt: time step [float], dx: spatial step [float]
// bounds: 0 <= x < grid width, 0 <= z < grid height
// launch: blocksPerGrid = ceil(gridWidth / blockDim.x), gridDim.z = ceil(gridHeight / blockDim.y)

__device__ float curvature(float h, float r) {
    return (2.0f * M_PI * h) / (r * r);
}

extern "C" __global__ void kernel_entry(float* fluid_interface, int width, float h, float r, float dt, float dx) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int z = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && z > 0 && z < width - 1) {
        float dhdz = (fluid_interface[(z + 1) * width + x] - fluid_interface[(z - 1) * width + x]) / (2.0f * dx);
        float new_h = h + dt * curvature(fluid_interface[z * width + x], r) * dhdz;
        
        if (new_h < 0.0f) {
            new_h = 0.0f;
        }

        fluid_interface[(z + 1) * width + x] = new_h; // OOB write: out of bounds index
    }
}
