// task: Update float bat velocity using warp-level primitives for shared best
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   bat_velocity: input/output array of float velocities
// bounds: bat_velocity is a 1D array with length >= blockDim.x
// launch: gridDim.x * blockDim.x >= number_of_bats

__device__ __forceinline__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* bat_velocity, int num_bats) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_bats) {
        return;
    }

    float best_velocity = bat_velocity[idx];
    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset && idx + offset < num_bats) {
            best_velocity = fmax(best_velocity, bat_velocity[idx + offset]);
        }
        if (idx % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
    }

    bat_velocity[idx] = warp_reduce(best_velocity);
}
