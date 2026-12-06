// task: Optimize production line balancing (float, equalize workload across stations, iterative).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *workload, float *target_load, int num_stations
// bounds: num_stations > 0
// launch: block size is equal to the number of stations

extern "C" __global__ void kernel_entry(float *workload, float *target_load, int num_stations) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_stations) return;

    // Initialize shared memory
    __shared__ float shared_workload[256];
    shared_workload[threadIdx.x] = workload[idx];
    __syncthreads();

    // Calculate the difference from target load
    float diff = shared_workload[threadIdx.x] - target_load[idx];

    // Update workload in global memory (WAW race introduced)
    workload[idx] = diff;  // Replaced atomicAdd with a plain non-atomic write
}
