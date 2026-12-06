// task: Count agents entering a specific virtual zone (float)
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(int* zones, float* agents, int num_agents, float threshold) {
    int zone_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (zone_id >= gridDim.x) return;

    int local_count = 0;
    for (int agent_id = threadIdx.x; agent_id < num_agents; agent_id += blockDim.x) {
        float distance = agents[agent_id] - zone_id;
        if (distance > threshold) {
            zones[zone_id] = local_count + 1; // WAW race here
            local_count++;
        }
    }

    __syncthreads();
}
