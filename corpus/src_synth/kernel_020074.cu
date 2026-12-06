// task: Update particle positions with a frictional force (double).
// injection_type: oob_read

// args:   x, y, z: particle positions (3 doubles per particle), v_x, v_y, v_z: velocities (3 doubles per particle), f_x, f_y, f_z: frictional forces (3 doubles per particle)
// bounds: gridDim.x * blockDim.x particles
// launch: 1D grid of blocks

extern "C" __global__ void kernel_entry(double* x, double* y, double* z,
                                         double* v_x, double* v_y, double* v_z,
                                         double* f_x, double* f_y, double* f_z) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ double sx, sy, sz, svx, svy, svz;
    sx = sy = sz = svx = svy = svz = 0.0;

    // Update velocity with frictional force
    svx += v_x[idx] + f_x[idx]; // OOB READ here
    svy += v_y[idx] + f_y[idx];
    svz += v_z[idx] + f_z[idx];

    // Apply updated velocity to position
    sx += svx;
    sy += svy;
    sz += svz;

    x[idx] = sx;
    y[idx] = sy;
    z[idx] = sz;

    __syncthreads();
}
