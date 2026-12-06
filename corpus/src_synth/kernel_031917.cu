// task: Aggregate trip times for all vehicles (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* vehicle_times - input array of trip times for each vehicle
// bounds: length of vehicle_times is a multiple of blockDim.x, gridDim.x * blockDim.x vehicles
// launch: gridDim.x = number of blocks, blockDim.x = number of vehicles per block

extern "C" __global__ void kernel_entry(float* vehicle_times) {
    int tid = threadIdx.x;
    float trip_time = vehicle_times[tid];

    // Perform reduction to get the total trip time for this block
    __shared__ float shared_times[256];
    shared_times[tid] = trip_time;

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            shared_times[tid] += shared_times[tid + s];
        }
    }

    // Write the result to global memory without syncthreads
    if (tid == 0) {
        vehicle_times[blockIdx.x * blockDim.x] = shared_times[0];
    }
}
