// task: Graph visualization: spring-electrical layout step (float forces)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   nodes: pointer to node positions (x0, y0, z0, ..., xn-1, yn-1, zn-1)
// bounds: node_positions is allocated with enough space for n elements
// launch: gridDim.x = ceil(n/256), blockDim.x = 256
extern "C" __global__ void kernel_entry(float* nodes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x) return;

    long long node_id = idx / 3; // Each node has 3 coordinates
    if (node_id >= gridDim.x * blockDim.x / 3) return;

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;

    for (long long other_id = 0; other_id < node_id; ++other_id) {
        float dx = nodes[other_id * 3] - nodes[node_id * 3];
        float dy = nodes[other_id * 3 + 1] - nodes[node_id * 3 + 1];
        float dz = nodes[other_id * 3 + 2] - nodes[node_id * 3 + 2];

        float dist = dx * dx + dy * dy + dz * dz;
        if (dist == 0.0f) continue; // Skip self

        dist = fmax(1.0f, sqrt(dist)); // Avoid division by zero and make it a bit bigger
        fx += dx / dist;
        fy += dy / dist;
        fz += dz / dist;

        float k = 100.0f * (node_id - other_id); // Spring constant
        float spring_dist = 10.0f; // Natural length of the spring
        float spring_force = k * (dist - spring_dist);
        fx -= dx * spring_force;
        fy -= dy * spring_force;
        fz -= dz * spring_force;
    }

    __syncthreads(); // Missing barrier

    nodes[node_id * 3] += fx;
    nodes[node_id * 3 + 1] += fy;
    nodes[node_id * 3 + 2] += fz;
}
