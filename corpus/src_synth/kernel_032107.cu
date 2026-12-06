// task: Calculate the average number of vehicles per square kilometer (float)
// injection_type: war_data_race

// args:   [int] num_vehicles - total number of vehicles
// bounds: num_vehicles >= 0
// launch: gridDim.x * blockDim.x must be greater than or equal to num_vehicles

extern "C" __global__ void kernel_entry(int* num_vehicles, float* avg_vehicles_per_km) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= *num_vehicles) return;

    // Calculate the number of vehicles per square kilometer
    float local_avg = (*num_vehicles) / 1000.0f; // Assuming 1 km^2 area for simplicity

    __shared__ float shared_sum[256];
    int tid = threadIdx.x;
    int s_idx = tid * 4;

    // Initialize shared memory
    if (tid < 256) {
        shared_sum[tid] = local_avg;
    }
    __syncthreads();

    // Reduce to a single value in shared memory
    for (int i = blockDim.x / 2; i > 0; i >>= 1) {
        if (tid < i) {
            shared_sum[tid] += shared_sum[tid + i];
        }
        __syncthreads();
    }

    // Remove the synchronization barrier here to introduce WAR race
    if (tid == 0) {
        atomicAdd(avg_vehicles_per_km, shared_sum[0]);
    }
}
