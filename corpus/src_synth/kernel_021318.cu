// task: Perform 3D float particle position update with periodic boundary conditions
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* velocities, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= 0 && x < width && y >= 0 && y < height && z >= 0 && z < depth) {
        float* pos = &positions[x * width * height + y * width + z];
        float* vel = &velocities[x * width * height + y * width + z];

        pos[0] += vel[0];
        pos[1] += vel[1];
        pos[2] += vel[2];

        // Apply periodic boundary conditions
        if (pos[0] >= 1.0f) pos[0] -= 1.0f;
        else if (pos[0] < 0.0f) pos[0] += 1.0f;

        if (pos[1] >= 1.0f) pos[1] -= 1.0f;
        else if (pos[1] < 0.0f) pos[1] += 1.0f;

        if (pos[2] >= 1.0f) pos[2] -= 1.0f;
        else if (pos[2] < 0.0f) pos[2] += 1.0f;
    }
}
