// task: Compute `double` precision density and mark particles for re-gridding
// injection_type: raw_data_race

// args:   double *density, double *positions, double cell_size, int num_particles
// bounds: num_particles > 0, positions is at least num_particles*3 elements
// launch: gridDim.x * blockDim.x >= num_particles

extern "C" __global__ void kernel_entry(double *density, double *positions, double cell_size, int num_particles) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_particles) {
        const double3 pos = {positions[idx*3], positions[idx*3+1], positions[idx*3+2]};
        const int xi = static_cast<int>(pos.x / cell_size);
        const int yi = static_cast<int>(pos.y / cell_size);
        const int zi = static_cast<int>(pos.z / cell_size);

        // Bounds check
        if (xi >= 0 && xi < gridDim.x && yi >= 0 && yi < gridDim.y && zi >= 0 && zi < gridDim.z) {
            atomicAdd(&density[zi * gridDim.x * gridDim.y + yi * gridDim.x + xi], 1.0);
        }
    }
}
