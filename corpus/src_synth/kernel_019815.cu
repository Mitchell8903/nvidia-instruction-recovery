// task: Compute squared displacements for diffusion coefficient (float).
// injection_type: raw_data_race

// args:   pos_x, pos_y, pos_z: positions of particles (float), disp_x, disp_y, disp_z: displacement accumulators (float)
// bounds: grid size is known at compile time
// launch: 1D block and grid with equal number of threads

extern "C" __global__ void kernel_entry(float* pos_x, float* pos_y, float* pos_z, float* disp_x, float* disp_y, float* disp_z) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx >= gridDim.x * blockDim.x) return;

    // Compute squared displacement
    float dx = pos_x[idx] - pos_x[0];
    float dy = pos_y[idx] - pos_y[0];
    float dz = pos_z[idx] - pos_z[0];
    disp_x[idx] += dx * dx;  // Race condition here
    disp_y[idx] += dy * dy;
    disp_z[idx] += dz * dz;
}
