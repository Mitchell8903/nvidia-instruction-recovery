// task: Compute traveltime tables using Eikonal solver (fast marching), 3D, single precision
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_dist: input distance map, out_dist: output distance map
// bounds: in_dist and out_dist are of size x_size * y_size * z_size
// launch: gridDim.x = (x_size + blockDim.x - 1) / blockDim.x
//         gridDim.y = (y_size + blockDim.y - 1) / blockDim.y
//         gridDim.z = (z_size + blockDim.z - 1) / blockDim.z
//         blockDim.x, blockDim.y, blockDim.z should be powers of 2 for best performance
extern "C" __global__ void kernel_entry(float* in_dist, float* out_dist, int x_size, int y_size, int z_size) {
    long long idx = (blockIdx.x * blockDim.x + threadIdx.x) +
                  ((blockIdx.y * blockDim.y + threadIdx.y) * x_size) +
                  ((blockIdx.z * blockDim.z + threadIdx.z) * x_size * y_size);

    if (idx < static_cast<long long>(x_size * y_size * z_size)) {
        float current_dist = in_dist[idx];
        float min_dist = current_dist;

        // Check neighbors
        int offsets[6][3] = { {-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1} };
        for (int i = 0; i < 6; ++i) {
            int nx = idx % x_size + offsets[i][0];
            int ny = (idx / x_size) % y_size + offsets[i][1];
            int nz = idx / (x_size * y_size) + offsets[i][2];

            if (nx >= 0 && nx < x_size && ny >= 0 && ny < y_size && nz >= 0 && nz < z_size) {
                long long nidx = nx + (ny * x_size) + (nz * x_size * y_size);
                float neighbor_dist = in_dist[nidx];
                if (neighbor_dist < min_dist) {
                    min_dist = neighbor_dist;
                }
            }
        }

        // Remove the synchronization barrier
        // __syncthreads();

        // Update distance
        out_dist[idx] = min_dist + 1.0f; // Assuming a step size of 1.0
    }
}
