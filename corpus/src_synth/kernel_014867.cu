// task: Filter hits based on detector region ID (int)
// injection_type: waw_data_race

// args:   hits_data[0]: float* - array of hit data, hits_data[1]: int* - array of detector region IDs, num_hits: int - number of hits, region_id_to_keep: int - the region ID to keep
// bounds: num_hits > 0, region_id_to_keep is a valid index in the region IDs array
// launch: grid-stride loop over hits

extern "C" __global__ void kernel_entry(float* hits_data[2], int num_hits, int region_id_to_keep) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_hits) {
        int region_id = hits_data[1][idx];
        if (region_id != region_id_to_keep) {
            hits_data[0][idx] = 0.0f; // Mark hit as invalid
        }
    }
}
