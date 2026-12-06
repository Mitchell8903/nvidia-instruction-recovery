// task: Batched quaternion normalization using warp-level `__shfl_sync` for sum of squares (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   quats - input quaternions, out_quats - output normalized quaternions
// bounds: quats is 4xN float array where N is the number of quaternions
// launch: grid-stride loop, one thread per quaternion

extern "C" __global__ void kernel_entry(float* quats, float* out_quats) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 4 * gridDim.x * blockDim.x / warpSize) return;

    __shared__ float shared_sum[32];
    int tid = threadIdx.x % warpSize;
    int wid = threadIdx.x / warpSize;
    float sum = 0.0f;

    for (int i = idx; i < 4 * gridDim.x * blockDim.x; i += 4 * blockDim.x) {
        __shared__ float q[4];
        if (i < 4 * gridDim.x * blockDim.x) {
            q[0] = quats[i];
            q[1] = quats[i + 1];
            q[2] = quats[i + 2];
            q[3] = quats[i + 3];
        }
        __syncthreads();

        sum += (q[0] * q[0]) + (q[1] * q[1]) + (q[2] * q[2]) + (q[3] * q[3]);
        shared_sum[tid] = sum;
        __syncthreads();

        for (int s = 1; s < warpSize; s *= 2) {
            if (tid >= s) {
                shared_sum[tid] += shared_sum[tid - s];
            }
            __syncthreads();
        }

        if (wid == 0 && tid == 0) out_quats[idx / 4] = sqrtf(shared_sum[0]);
    }
}
