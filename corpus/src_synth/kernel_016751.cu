// task: Process `int` customer service event, updating `float` server idle time and scheduling new `int` customer arrival.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   event_id (int), server_id (int), idle_time (float*), arrival_times (int*)
// bounds: event_id < num_events, server_id < num_servers
// launch: 1 block with gridDim.x = num_servers

extern "C" __global__ void kernel_entry(int event_id, int server_id, float* idle_time, int* arrival_times) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < server_id) {
        return;
    }

    // Access shared memory
    extern __shared__ char shmem[];
    float* local_idle_time = reinterpret_cast<float*>(shmem);
    int* local_arrival_times = reinterpret_cast<int*>(shmem + sizeof(float));

    // Initialize shared memory
    local_idle_time[0] = idle_time[idx];
    local_arrival_times[0] = arrival_times[idx];

    __syncthreads();

    // Process event
    if (local_arrival_times[0] <= event_id) {
        float new_idle_time = local_idle_time[0] + 1.0f; // Simulate processing time
        idle_time[idx] = new_idle_time;
        arrival_times[idx] = event_id + 10; // Schedule next arrival
    }

    __syncthreads();
}
