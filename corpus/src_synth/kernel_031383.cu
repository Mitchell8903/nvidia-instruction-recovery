// task: Determine grid cell fault flags (int8, from input geometry)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* __restrict__ positions, char* __restrict__ fault_flags, int num_points, const int* __restrict__ grid_bounds) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    // Bounds check for position access
    if (positions[idx] < 0.0f || positions[idx] > static_cast<float>(grid_bounds[0])) return;

    int flag_idx = idx / 8; // Assuming each byte can hold 8 fault flags
    char& flag_byte = fault_flags[flag_idx];
    int bit_pos = idx % 8;
    
    // Remove the synchronization barrier
    // __syncthreads();

    // Set the corresponding bit to 1 (fault)
    flag_byte |= (1 << bit_pos);
}
