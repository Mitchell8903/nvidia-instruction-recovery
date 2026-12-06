// task: Output squared distance to nearest 2D site (double).
// injection_type: war_data_race

// args:   x,y - coordinates of point in space (double)
// bounds: none
// launch: arbitrary grid/block size

extern "C" __global__ void kernel_entry(double *x, double *y, int *indices, int num_sites) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_sites) return;

    double px = x[idx];
    double py = y[idx];

    double min_dist_squared = __FLT_MAX__;
    for (int i = 0; i < num_sites; ++i) {
        double sx = x[i];
        double sy = y[i];
        double dx = px - sx;
        double dy = py - sy;
        double dist_squared = dx * dx + dy * dy;
        if (dist_squared < min_dist_squared) {
            min_dist_squared = dist_squared; // WAR: Missing __syncthreads() here
        }
    }

    indices[idx] = idx; // Placeholder for actual site index
}
