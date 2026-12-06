// task: Calculate `int` particle IDs for particles in a specific domain region
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(int* input_ids, int* output_ids, int domain_start, int domain_end) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        int particle_id = input_ids[idx];
        if (particle_id >= domain_start && particle_id <= domain_end) {
            // WAW data race vulnerability injected here
            output_ids[0] = particle_id; // Write to the same address unconditionally
        } else {
            output_ids[0] = -1; // Outside domain
        }
    }
}
