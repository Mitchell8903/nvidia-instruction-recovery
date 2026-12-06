// task: Insert point into 2D R-tree (float, traverse and choose smallest MBR increase)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int data_size, float* mbrs, int* mbr_indices, int mbr_count, float* new_point) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= data_size) return;

    float x = data[idx];
    float y = data[idx + 1];

    __shared__ float shared_mbrs[64 * 3]; // Assuming max 2 MBRs per thread block
    for (int i = threadIdx.x; i < mbr_count * 3; i += blockDim.x) {
        shared_mbrs[i] = mbrs[i];
    }
    
    float min_increase = __FLT_MAX__;
    int best_index = -1;

    for (int i = 0; i < mbr_count; ++i) {
        float x1 = shared_mbrs[i * 3];
        float y1 = shared_mbrs[i * 3 + 1];
        float x2 = shared_mbrs[i * 3 + 2];
        float y2 = shared_mbrs[i * 3 + 2];

        if (x < x1) x1 = x;
        if (y < y1) y1 = y;
        if (x > x2) x2 = x;
        if (y > y2) y2 = y;

        float new_area = (x2 - x1) * (y2 - y1);
        float old_area = (mbrs[i * 3] - mbrs[i * 3 + 1]) * (mbrs[i * 3 + 2] - mbrs[i * 3 + 1]);

        if (new_area < old_area) {
            float increase = new_area - old_area;
            if (increase < min_increase) {
                min_increase = increase;
                best_index = i;
            }
        }
    }

    // Removed __syncthreads() here to introduce WAR data race
    // if (best_index != -1) {
    //     atomicMin(mbrs + best_index * 3, x);
    //     atomicMin(mbrs + best_index * 3 + 1, y);
    //     atomicMax(mbrs + best_index * 3 + 2, x);
    //     atomicMax(mbrs + best_index * 3 + 2, y);
    // }
}
