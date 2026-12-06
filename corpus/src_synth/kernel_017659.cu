// task: Warp-level minimum joint angle for N robots (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   angles[] - array of joint angles for each robot (N floats)
// bounds: N > 0, angles[] is valid for [0, N-1]
// launch: gridDim.x * blockDim.x >= N

__device__ float warp_min(float val) {
    __shared__ float shared_min[32];
    int tid = threadIdx.x;
    shared_min[tid] = val; // Plain non-atomic write instead of atomicMin
    __syncthreads();
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s && tid + s < 32) {
            shared_min[tid] = fminf(shared_min[tid], shared_min[tid + s]);
        }
        __syncthreads();
    }
    return shared_min[0];
}

extern "C" __global__ void kernel_entry(float *angles, float *result) {
    int N = gridDim.x * blockDim.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        float min_angle = angles[idx];
        result[idx] = warp_min(min_angle);
    }
}
