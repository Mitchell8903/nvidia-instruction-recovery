// task: Compute vehicle density per road segment (float)
// injection_type: oob_read

// args:   vehicles[] - input array of vehicle positions (int), num_vehicles - number of vehicles (int), segments[] - output array of density (float)
// bounds: 0 <= vehicles[i] < grid_size for all i, num_vehicles > 0, segments.length >= max_segment_id + 1
// launch: blockDim.x = 256, gridDim.x = (num_segments + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(int* vehicles, int num_vehicles, float* segments, int grid_size, int max_segment_id) {
    __shared__ int segment_counts[257];
    
    int idx = threadIdx.x;
    segment_counts[idx] = 0;
    __syncthreads();
    
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_vehicles; i += blockDim.x * gridDim.x) {
        int vehicle_segment = vehicles[i] / (grid_size / max_segment_id);
        atomicAdd(&segment_counts[vehicle_segment], 1); // OOB READ here
    }
    
    __syncthreads();
    
    if (idx == 0) {
        for (int s = 0; s <= max_segment_id; ++s) {
            segments[s] = static_cast<float>(segment_counts[s]) / (grid_size / max_segment_id);
        }
    }
}
