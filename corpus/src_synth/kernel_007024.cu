// task: Calculate non-bonded forces with a variable cutoff distance array (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos - input positions of particles in 3D space (float4 pointer)
//         charges - input charges of particles (float pointer)
//         cutoffs - input cutoff distances for each particle pair (double pointer)
//         num_particles - number of particles (int)
// bounds: pos[i], charges[i] are valid for 0 <= i < num_particles
//         cutoffs[i] is valid for 0 <= i < num_particles * (num_particles - 1) / 2
// launch: gridDim.x = ceil(num_particles / blockDim.x)

extern "C" __global__ void kernel_entry(float4* pos, float* charges, double* cutoffs, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    for (int j = 0; j < num_particles; ++j) {
        if (idx == j) continue;
        double dx = pos[j].x - pos[idx].x;
        double dy = pos[j].y - pos[idx].y;
        double dz = pos[j].z - pos[idx].z;
        double r2 = dx * dx + dy * dy + dz * dz;

        int pair_idx = idx < j ? (idx * (idx + 1) / 2 + j) : ((j * (j + 1) / 2) + idx);
        if (r2 <= cutoffs[pair_idx] * cutoffs[pair_idx]) {
            double r = sqrt(r2);
            double force_magnitude = charges[idx] * charges[j] / (4.0 * M_PI * r2 * r);

            float3 force;
            force.x = force_magnitude * dx / r;
            force.y = force_magnitude * dy / r;
            force.z = force_magnitude * dz / r;

            // Apply the force to both particles
            atomicAdd(&pos[idx].x, force.x);
            atomicAdd(&pos[idx].y, force.y);
            atomicAdd(&pos[idx].z, force.z);

            atomicAdd(&pos[j].x, -force.x);
            atomicAdd(&pos[j].y, -force.y);
            atomicAdd(&pos[j].z, -force.z);
        }
    }
}
