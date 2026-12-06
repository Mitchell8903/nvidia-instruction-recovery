// task: Compute optimal parking locations for trucks (int, proximity search, grid-based).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   truck_count: number of trucks to park
// bounds: truck_count >= 0
// launch: grid-stride loop over trucks
extern "C" __global__ void kernel_entry(int* truck_coords, int truck_count, int map_width, int map_height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= truck_count) return;

    int x = truck_coords[idx * 2];
    int y = truck_coords[idx * 2 + 1];

    // Check bounds
    if (x < 0 || x >= map_width || y < 0 || y >= map_height) {
        return;
    }

    int min_distance = INT_MAX;
    int best_x = -1, best_y = -1;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = x + dx;
            int ny = y + dy;

            // Bounds check
            if (nx >= 0 && nx < map_width && ny >= 0 && ny < map_height) {
                // Assuming a simple proximity metric: Manhattan distance
                int distance = abs(nx - x) + abs(ny - y);
                if (distance < min_distance) {
                    min_distance = distance;
                    best_x = nx;
                    best_y = ny;
                }
            }
        }
    }

    // Missing __syncthreads() here allows a race condition
    // truck_coords[idx * 2] = best_x;
    // truck_coords[idx * 2 + 1] = best_y;

    __syncthreads(); // Move __syncthreads() to before the write instead of after it

    truck_coords[idx * 2] = best_x;
    truck_coords[idx * 2 + 1] = best_y;
}
