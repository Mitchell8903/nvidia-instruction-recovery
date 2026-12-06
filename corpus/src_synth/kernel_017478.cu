// task: Apply joint velocity limits to N joint velocity vectors (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   vel_ptr: pointer to the input joint velocity vectors, limits_ptr: pointer to the joint velocity limits, n_joints: number of joints
// bounds: n_joints > 0
// launch: N threads (n_joints) per block, at least one block

__device__ float clamp(float value, float min_val, float max_val) {
    return fmaxf(fminf(value, max_val), min_val);
}

extern "C" __global__ void kernel_entry(float* vel_ptr, const float* limits_ptr, int n_joints) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_joints) return;

    if (threadIdx.x % 2 == 0) { // Divergent barrier
        __syncthreads();
    }

    vel_ptr[idx] = clamp(vel_ptr[idx], -limits_ptr[idx], limits_ptr[idx]);
}
