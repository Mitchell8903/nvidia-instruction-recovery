// task: Create a vertex-adjacency list for all points in the triangulation (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points: input array of points [x1, y1, z1, x2, y2, z2, ...], n_points: number of points in the input array
// bounds: none
// launch: grid-stride loop over all points

extern "C" __global__ void kernel_entry(const int* points, int* adjacency_list, const int n_points) {
    const long long point_index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (point_index >= n_points) return;

    const int x = points[point_index * 3];
    const int y = points[point_index * 3 + 1];
    const int z = points[point_index * 3 + 2];

    // Assuming a simple adjacency list where each point's adjacent points are stored in sequence
    for (int i = 0; i < n_points; ++i) {
        if (i != point_index) {
            const int ax = points[i * 3];
            const int ay = points[i * 3 + 1];
            const int az = points[i * 3 + 2];

            // Simple distance check (Euclidean distance squared)
            if ((x - ax) * (x - ax) + (y - ay) * (y - ay) + (z - az) * (z - az) < 100) {
                adjacency_list[point_index * n_points + i] = 1;
            } else {
                adjacency_list[point_index * n_points + i] = 0;
            }
        }
    }
}
