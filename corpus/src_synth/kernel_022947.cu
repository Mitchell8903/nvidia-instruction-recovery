// task: Update particle positions (double) incorporating a repulsion term from other particles.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos - input/output array of particle positions [double*]
//         mass - input array of particle masses [double*]
//         charge - input array of particle charges [int*]
//         grid_size - grid size for boundary checks [int]
// bounds: pos, mass, charge are allocated with sufficient space
// launch: dim3(grid_size), 1

extern "C" __global__ void kernel_entry(double *pos, double *mass, int *charge, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= grid_size) return;

    double repulsion_force = 0.0;
    for (long long j = 0; j <= grid_size; ++j) { // Out-of-bounds read here
        if (j == idx) continue;
        
        double dx = pos[idx * 2] - pos[j * 2]; // Shifted index by +1 here
        double dy = pos[idx * 2 + 1] - pos[j * 2 + 1];
        double distance_squared = dx * dx + dy * dy;

        // Avoid division by zero and prevent divergence
        if (distance_squared == 0.0) {
            distance_squared = 1.0;
        }

        double force_factor = charge[idx] * charge[j] / distance_squared;
        repulsion_force += force_factor * dx / distance_squared + force_factor * dy / distance_squared;
    }
    
    pos[idx * 2] += repulsion_force * mass[idx];
    pos[idx * 2 + 1] += repulsion_force * mass[idx];
}
