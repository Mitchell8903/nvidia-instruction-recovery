// task: Calculate max velocity magnitude using `__shfl_xor_sync` (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   velocities: float pointer to device memory containing velocity vectors
// bounds: velocities points to an array of at least n elements, where each element is a 3D vector
// launch: gridDim.x * blockDim.x >= n
extern "C" __global__ void kernel_entry(float* velocities) {
    extern __shared__ float shared[];

    int idx = threadIdx.x;
    int stride = blockDim.x;

    // Load velocity data into shared memory with bounds check
    if (idx < 3 * gridDim.x * blockDim.x) {
        shared[idx] = velocities[idx];
    }

    // Remove the syncthreads here to introduce WAR race
    // __syncthreads();

    // Reduce to max using __shfl_xor_sync
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (idx < s) {
            float val = fmaxf(shared[idx], shared[idx + s]);
            shared[idx] = __shfl_xor_sync(0xFFFFFFFF, val, idx, s);
        }
        __syncthreads();
    }

    // Write result to global memory
    if (idx == 0) {
        velocities[gridDim.x * blockDim.x - 1] = shared[0];
    }
}
