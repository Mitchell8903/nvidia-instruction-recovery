// task: Compute N relative poses between two robot end-effectors (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   poses1 - Pointer to first robot end-effector positions (float*), size N
//         poses2 - Pointer to second robot end-effector positions (float*), size N
//         rel_poses - Output pointer for relative poses (float*), size N
// bounds: N > 0, poses1 and poses2 are valid pointers to arrays of at least N floats
// launch: kernel must be launched with gridDim.x = 1 and blockDim.x = N

extern "C" __global__ void kernel_entry(float* poses1, float* poses2, float* rel_poses, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    if (threadIdx.x < N / 2) {
        __syncthreads(); // Introduce barrier divergence
    }

    float dx = poses2[idx] - poses1[idx];
    rel_poses[idx] = dx;
}
