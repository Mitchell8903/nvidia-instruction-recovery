// task: Warp-level sum of IK errors (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float warpReduceSum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* ik_errors, float* warp_sums, int num_elements) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_elements) return;

    float sum = 0.0f;
    for (int i = tid; i < num_elements; i += blockDim.x * gridDim.x) {
        sum += ik_errors[i];
    }

    __syncthreads();
    sum = warpReduceSum(sum);

    if (tid % warpSize == 0) {
        warp_sums[tid / warpSize] = sum;
    }
}
