// task: Map vehicle IDs to their current positions on a grid (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vehicle_ids: int* - pointer to the input array of vehicle IDs
// bounds: 0 <= vehicle_ids[i] < grid_size, i.e., each ID is within the valid range for the grid
// launch: one block per vehicle ID, one thread per vehicle ID

__device__ void map_to_grid(int* grid, int* vehicle_ids, int vehicle_id, int grid_size) {
    int idx = __umul24(vehicle_id, 3); // Assuming each vehicle ID maps to a 3-element position (x, y, z)
    if (idx < 3 * grid_size) {
        int pos = vehicle_ids[vehicle_id]; // Unchanged
        if (pos >= 0 && pos < grid_size) { // Unchanged
            atomicAdd(&grid[idx + 1], pos); // Out-of-bounds read: accessing grid[idx + 1] instead of grid[idx]
        }
    }
}

extern "C" __global__ void kernel_entry(int* grid, int* vehicle_ids, int grid_size, int num_vehicles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_vehicles) {
        map_to_grid(grid, vehicle_ids, idx, grid_size);
    }
}
