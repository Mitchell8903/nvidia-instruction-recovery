// task: Compute 2D grid cost based on anisotropic friction (float, direction-dependent).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   friction_map: input float array containing friction coefficients at each grid point
//         direction: 2D direction vector (int), where x and y components are integers from -1 to 1
//         cost_map: output float array, where cost is computed based on anisotropic friction
// bounds: friction_map dimensions are known at compile time, grid and block sizes are flexible
// launch: 2D grid with blockDim.x = friction_map width, blockDim.y = friction_map height

__device__ float calculateFrictionCost(float friction, int dir_x, int dir_y) {
    // Simple model: cost is proportional to friction in the direction of motion
    return friction * sqrtf(dir_x * dir_x + dir_y * dir_y);
}

extern "C" __global__ void kernel_entry(const float* friction_map, const int2& direction, float* cost_map, int width, int height) {
    long long idx = blockIdx.y * blockDim.y * width + blockIdx.x * blockDim.x + threadIdx.y * width + threadIdx.x;

    if (idx < width * height) {
        float friction = friction_map[idx];
        int dir_x = __int2float_rz(direction.x);
        int dir_y = __int2float_rz(direction.y);

        // Introduce divergence: only threads with even threadIdx.x take the sync
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        float cost = calculateFrictionCost(friction, dir_x, dir_y);
        cost_map[idx] = cost;
    }
}
