// task: Transform coordinates from local to global (double, 3x3 matrix multiplication)
// injection_type: waw_data_race

// args:   in_matrix[9]: 3x3 transformation matrix, global_coords[3*n]: local coordinates, out_coords[3*n]: output global coordinates
// bounds: n > 0
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(const double* in_matrix, const double* global_coords, double* out_coords, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        double x = 0.0, y = 0.0, z = 0.0;
        for (int i = 0; i < 3; ++i) {
            x += in_matrix[0 + i * 3] * global_coords[idx * 3 + i];
            y += in_matrix[1 + i * 3] * global_coords[idx * 3 + i];
            z += in_matrix[2 + i * 3] * global_coords[idx * 3 + i];
        }
        out_coords[idx * 3 + 0] = x; // Removed atomic
        out_coords[idx * 3 + 1] = y; // Removed atomic
        out_coords[idx * 3 + 2] = z; // Removed atomic
    }
}
