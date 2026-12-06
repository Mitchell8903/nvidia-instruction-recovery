// task: 3D FVM cell flux aggregation (summing face fluxes, double)
// injection_type: oob_write

extern "C" __global__ void kernel_entry(double* d_flux, double* d_face_flux, int num_cells, int face_per_cell) {
    int cell_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell_id >= num_cells) return;

    double aggregated_flux = 0.0;
    for (int face_id = 0; face_id < face_per_cell; ++face_id) {
        int face_idx = cell_id * face_per_cell + face_id;
        aggregated_flux += d_face_flux[face_idx];
    }
    d_flux[cell_id] = aggregated_flux; // OOB write
}
