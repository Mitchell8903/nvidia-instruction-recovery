// task: Apply a global strain tensor to atomic coordinates (double, matrix-vector product)
// injection_type: raw_data_race

// args:   double* coords - atomic coordinates; double* strain - global strain tensor; double* result - output coordinates; int n_atoms - number of atoms; int coord_dim - dimensionality of the coordinate space
// bounds: n_atoms > 0, coord_dim > 0
// launch: blockDim.x * blockDim.y * blockDim.z == n_atoms

extern "C" __global__ void kernel_entry(double* coords, double* strain, double* result, int n_atoms, int coord_dim) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n_atoms) return;

    for (int i = 0; i < coord_dim; ++i) {
        result[idx * coord_dim + i] += coords[idx * coord_dim + i]; // Removed __syncthreads()
        for (int j = 0; j < coord_dim; ++j) {
            result[idx * coord_dim + i] += strain[i * coord_dim + j] * coords[idx * coord_dim + j];
        }
    }
}
