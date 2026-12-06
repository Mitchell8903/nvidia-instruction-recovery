// task: Find maximum vertical velocity in a convective updraft region using cooperative groups (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *u_data, float *v_data, int width, int height
// bounds: width > 0, height > 0
// launch: threads per block = 16 x 16

__device__ float findMaxVerticalVelocity(float u, float v) {
    return (u > v) ? u : v;
}

extern "C" __global__ void kernel_entry(float *u_data, float *v_data, int width, int height, float *max_velocity) {
    __shared__ float shared_max[16];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    float local_max = (x < width && y < height) ? findMaxVerticalVelocity(u_data[y * width + x], v_data[y * width + x]) : -1.0f;

    // Reduce within block
    for (int s = 8; s > 0; s >>= 1) {
        __syncthreads();
        if (threadIdx.x < s) {
            local_max = findMaxVerticalVelocity(local_max, __shfl_down_sync(0xFFFFFFFF, local_max, s));
        }
    }

    // Store in shared memory
    int idx = threadIdx.x;
    shared_max[idx] = local_max;

    __syncthreads();

    // Reduce within block again to get the max for this block
    while (idx < 8) {
        if (threadIdx.x < idx) {
            shared_max[threadIdx.x] = findMaxVerticalVelocity(shared_max[threadIdx.x], shared_max[idx]);
        }
        idx >>= 1;
        __syncthreads();
    }

    // Write the max of this block to global memory
    if (threadIdx.x == 0) {
        max_velocity[blockIdx.y] = shared_max[0]; // Removed atomicMax for WAW race
    }
}
