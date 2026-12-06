// task: Calculate float average position of the salp swarm
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float calc_avg_pos(float *pos_ptr, int n) {
    long long idx = blockIdx.x + blockIdx.y * gridDim.x;
    long long stride = blockDim.x * gridDim.x;
    float sum = 0.0f;

    for (long long i = idx; i < n; i += stride) {
        sum += pos_ptr[i];
    }

    return sum / n;
}

extern "C" __global__ void kernel_entry(float *avg_pos, float *pos_ptr, int n) {
    *avg_pos = calc_avg_pos(pos_ptr, n); // Missing synchronization barrier
}
