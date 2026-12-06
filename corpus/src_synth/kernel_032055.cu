// task: Determine the most congested entry point to the network (int)
// injection_type: raw_data_race

extern "C" __global__ void kernel_entry(int* network_entries, int* congestion_levels, int N, int M) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    // Initialize congestion level for the current entry
    congestion_levels[idx] = 0;

    // Loop through all entries to determine congestion
    for (int i = 0; i < M; ++i) {
        const int entry_idx = idx * M + i;
        if (entry_idx >= N) continue;

        // Check if the current entry is congested
        if (network_entries[entry_idx] > 10) { // Assuming a threshold of 10 for congestion
            atomicAdd(&congestion_levels[idx], 1);
        }
    }

    // Removed __syncthreads()
}
