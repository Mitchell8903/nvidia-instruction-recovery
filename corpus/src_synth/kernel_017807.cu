// task: Compute total path length for a given trajectory (float, warp reduction).
// injection_type: safe

#include <cuda_runtime.h>

// args:   positions: float* - Pointer to an array of trajectory positions [x1, y1, z1, x2, y2, z2, ...]
// bounds: positions is not null; length is a multiple of 3 (x, y, z coordinates); length > 0
// launch: at least one block; grid size and block size are multiples of warp size

extern "C" __global__ void kernel_entry(float* positions, float* total_path_length, int length) {
    extern __shared__ float s_data[];

    // Index of this thread in the global array
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    // Calculate distance for each pair of points and store in shared memory
    if (2 * index + 1 < length) {
        float dx = positions[2 * index] - positions[2 * index + 3];
        float dy = positions[2 * index + 1] - positions[2 * index + 4];
        float dz = positions[2 * index + 2] - positions[2 * index + 5];
        s_data[threadIdx.x] = sqrtf(dx * dx + dy * dy + dz * dz);
    } else {
        s_data[threadIdx.x] = 0.0f;
    }

    __syncthreads();

    // Warp reduction to compute total path length
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        atomicAdd(total_path_length, s_data[0]);
    }
}
