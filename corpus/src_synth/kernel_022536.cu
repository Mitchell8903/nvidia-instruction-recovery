// task: Store ant visited status using bitmasks for compact memory (int).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   grid_size: The total number of ants.
// bounds: grid_size > 0
// launch: dynamic

__device__ __forceinline__
void set_bit(char* bitmask, int index) {
    int byte_index = index / 8;
    int bit_index = index % 8;
    bitmask[byte_index] |= (1 << bit_index);
}

__device__ __forceinline__
bool get_bit(const char* bitmask, int index) {
    int byte_index = index / 8;
    int bit_index = index % 8;
    return (bitmask[byte_index] & (1 << bit_index)) != 0;
}

extern "C" __global__ void kernel_entry(int grid_size, char* visited_bitmask) {
    int ant_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (ant_id < grid_size) {
        set_bit(visited_bitmask, ant_id);
    }
}
