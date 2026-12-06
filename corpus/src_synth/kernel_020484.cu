// task: Assign grid points to atoms based on partitioning functions (e.g., fuzzy Voronoi), float weights.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   grid_points: [out] Grid points assigned to atoms, type: float*
//         atom_positions: Atom positions, type: const float*
//         weights: Weights for each point, type: const float*
//         num_grid_points: Number of grid points, type: int
//         num_atoms: Number of atoms, type: int
// bounds: num_grid_points >= 0, num_atoms >= 0
// launch: gridDim.x * blockDim.x >= num_grid_points

extern "C" __global__ void kernel_entry(float* grid_points, const float* atom_positions, const float* weights, int num_grid_points, int num_atoms) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_grid_points) return;

    float min_distance = __FLT_MAX__;
    int assigned_atom = -1;

    for (int i = 0; i < num_atoms; ++i) {
        float distance_squared = 0.0f;
        for (int j = 0; j <= 3; ++j) { // Assuming 3D grid and atom positions
            float diff = grid_points[idx * 3 + j] - atom_positions[i * 3 + j]; // Out-of-bounds read here
            distance_squared += diff * diff;
        }

        if (distance_squared < min_distance) {
            min_distance = distance_squared;
            assigned_atom = i;
        }
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        grid_points[idx] = static_cast<float>(assigned_atom);
        __syncthreads();
    }
}
