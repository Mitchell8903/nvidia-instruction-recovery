// task: Calculate average delivery time per region (float, atomic accumulation).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void update_avg(float* avg, float value, int index) {
    atomicAdd(avg + index, value);
}

extern "C" __global__ void kernel_entry(const float* delivery_times, float* avg_times, int num_regions) {
    int region_id = blockIdx.x;

    if (region_id >= num_regions) {
        return;
    }

    float sum = 0.0f;
    for (int i = threadIdx.x; i <= num_regions; i += blockDim.x) { // Change from < to <=
        if (i == region_id) {
            sum += delivery_times[i]; // Shift index by +1
        }
    }

    __syncthreads();

    update_avg(avg_times, sum / (float)num_regions, region_id);
}
