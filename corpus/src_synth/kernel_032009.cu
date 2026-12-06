// task: Determine vehicle desired speed based on road type and traffic (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *desired_speeds - output array for desired speeds
// bounds: gridDim.x * blockDim.x == number of unique locations
// launch: 1D block, variable grid size

__device__ float get_desired_speed(float traffic, int road_type) {
    if (road_type == 0) { // highway
        return fminf(120.0f * sqrtf(traffic / 3600.0f), 150.0f);
    } else if (road_type == 1) { // city street
        return fminf(30.0f * traffic, 40.0f);
    } else { // residential area
        return fminf(20.0f * traffic, 35.0f);
    }
}

extern "C" __global__ void kernel_entry(float *desired_speeds, const int *road_types, const float *traffic_levels) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    if (threadIdx.x < 16) { // Divergent condition
        __syncthreads();
    }
    desired_speeds[idx] = get_desired_speed(traffic_levels[idx], road_types[idx]);
}
