// task: Evaluate electric potential on a grid from point charges (float, direct summation `phi = sum(q_i/r_i)`)
// injection_type: divergent_thread

// args:   charges: float pointer to point charges, positions: float 3D pointer to charges' positions, grid_points: float 3D pointer to grid points where potential is calculated, num_charges: int number of charges, num_grid_points: int number of grid points
// bounds: charges and positions have the same length, grid_points has dimensions (num_grid_points, 3), charges are non-zero, positions are unique
// launch: grid size must be large enough to cover all grid points, block size can vary but should not exceed 1024

extern "C" __global__ void kernel_entry(float *charges, float *positions, float *grid_points, int num_charges, int num_grid_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_grid_points) return;

    float phi = 0.0f;
    for (int i = 0; i < num_charges; ++i) {
        float dx = grid_points[idx * 3] - positions[i * 3];
        float dy = grid_points[idx * 3 + 1] - positions[i * 3 + 1];
        float dz = grid_points[idx * 3 + 2] - positions[i * 3 + 2];
        float r = sqrtf(dx * dx + dy * dy + dz * dz);
        if (r > 0.0f) {
            phi += charges[i] / r;
        }
    }

    if (threadIdx.x < 16) { __syncthreads(); } // Injected barrier divergence

    grid_points[idx * 3] = phi; // Storing potential in the x-coordinate of the grid point
}
