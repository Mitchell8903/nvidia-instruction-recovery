// task: Compute pairwise Coulombic forces using a shared memory cache for positions (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   positions: float pointer to device array of [N, 3] floats representing particle positions
// bounds: N must be a multiple of blockDim.x and blockDim.y
// launch: gridDim.x * blockDim.x = N / 3; gridDim.y = 1

extern "C" __global__ void kernel_entry(const float* positions, float* forces, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= N || idy >= N || idx == idy) return;

    __shared__ float shared_pos[3];

    // Load positions into shared memory
    if (threadIdx.x == idx % blockDim.x && threadIdx.y == idy % blockDim.y) {
        shared_pos[0] = positions[idx * 3];
        shared_pos[1] = positions[idx * 3 + 1];
        shared_pos[2] = positions[idx * 3 + 2];
    }
    __syncthreads();

    float dx = shared_pos[0] - positions[idy * 3];
    float dy = shared_pos[1] - positions[idy * 3 + 1];
    float dz = shared_pos[2] - positions[idy * 3 + 2];

    float r2 = dx * dx + dy * dy + dz * dz;
    if (r2 == 0.0f) return; // Avoid division by zero

    float force = 1.0f / r2;

    forces[idx * N + idy] = force * dx;
    forces[idy * N + idx] = -force * dx;
}
