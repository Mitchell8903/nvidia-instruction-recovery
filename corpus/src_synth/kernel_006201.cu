// task: Update positions of particles on a surface using projection (float, nearest point on mesh)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos_in [input particle positions], pos_out [output projected particle positions], mesh_positions [mesh vertex positions], num_particles [number of particles], mesh_size [number of mesh vertices]
// bounds: num_particles > 0, mesh_size > 0
// launch: at least one block with enough threads to cover all particles

extern "C" __global__ void kernel_entry(float* pos_in, float* pos_out, const float* mesh_positions, int num_particles, int mesh_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float px = pos_in[idx * 3];
    float py = pos_in[idx * 3 + 1];
    float pz = pos_in[idx * 3 + 2];

    float min_dist = __FLT_MAX__;
    int nearest_vertex = -1;

    for (int i = 0; i < mesh_size; ++i) {
        float vx = mesh_positions[i * 3];
        float vy = mesh_positions[i * 3 + 1];
        float vz = mesh_positions[i * 3 + 2];

        float dx = px - vx;
        float dy = py - vy;
        float dz = pz - vz;

        float dist = sqrtf(dx * dx + dy * dy + dz * dz);

        if (dist < min_dist) {
            nearest_vertex = i; // Removed __syncthreads()
            min_dist = dist;
        }
    }

    pos_out[idx * 3] = mesh_positions[nearest_vertex * 3];
    pos_out[idx * 3 + 1] = mesh_positions[nearest_vertex * 3 + 1];
    pos_out[idx * 3 + 2] = mesh_positions[nearest_vertex * 3 + 2];
}
