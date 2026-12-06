// task: Compute edge lengths for cloth/soft body (float3 p1, p2, float edge_length)
// injection_type: raw_data_race

extern "C" __global__ void kernel_entry(const float3* positions, float* edge_lengths, int num_points) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_points - 1) {
        const float3 p1 = positions[i];
        const float3 p2 = positions[i + 1];
        float length_squared = powf(p2.x - p1.x, 2) + powf(p2.y - p1.y, 2) + powf(p2.z - p1.z, 2);
        edge_lengths[i] = sqrtf(length_squared); // Race here
    }
}
