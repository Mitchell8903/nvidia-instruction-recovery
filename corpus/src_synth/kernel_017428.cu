// task: Cooperative group reduce IK errors for larger robot groups (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* ik_errors, float* reduced_ik_errors, int num_groups) {
    const int group_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (group_id >= num_groups) return;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < 16 && i + threadIdx.x < 16; i += blockDim.x) {
        sum += ik_errors[group_id * 16 + i];
    }
    __syncthreads();

    if (blockDim.x > 1) {
        int stride = blockDim.x / 2;
        while (stride > 0) {
            if (threadIdx.x < stride) {
                sum += __shfl_down_sync(0xFFFFFFFF, sum, stride);
            }
            __syncthreads();
            stride >>= 1;
        }
    }

    if (threadIdx.x == 0) {
        reduced_ik_errors[group_id] = sum;
    }
}
