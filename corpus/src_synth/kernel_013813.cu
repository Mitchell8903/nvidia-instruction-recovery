// task: Dose calculation, float, Monte Carlo step for photon transport, global memory
// injection_type: oob_read

// args:   dose_map: output array of float values, position_x: input array of x positions, position_y: input array of y positions, position_z: input array of z positions, step_size: input scalar step size, num_photons: number of photons to simulate
// bounds: dose_map is at least as large as the grid dimensions specified by the launch configuration, position_x, position_y, and position_z are at least as long as num_photons, step_size is positive
// launch: grid stride loop with each thread simulating one photon

extern "C" __global__ void kernel_entry(float* dose_map, float* position_x, float* position_y, float* position_z, float step_size, int num_photons) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid >= static_cast<long long>(num_photons)) {
        return;
    }
    
    long long x_idx = static_cast<long long>(position_x[tid] / step_size);
    long long y_idx = static_cast<long long>(position_y[tid] / step_size);
    long long z_idx = static_cast<long long>(position_z[tid] / step_size);

    if (x_idx >= 0 && x_idx < blockDim.x * gridDim.x &&
        y_idx >= 0 && y_idx < blockDim.y * gridDim.y &&
        z_idx >= 0 && z_idx < blockDim.z * gridDim.z) {
        
        atomicAdd(&dose_map[z_idx * (blockDim.x * gridDim.x * blockDim.y * gridDim.y) + y_idx * (blockDim.x * gridDim.x) + x_idx], step_size);
    }
    
    // Introduce out-of-bounds read vulnerability
    if (tid == 0) {
        float value = dose_map[z_idx * (blockDim.x * gridDim.x * blockDim.y * gridDim.y) + y_idx * (blockDim.x * gridDim.x) + x_idx + 1];
    }
}
