// task: Perform track extrapolation to a new detector layer (float)
// injection_type: waw_data_race

// args:   float* positions - input particle positions, float* directions - input particle directions, float* weights - input particle weights, float* layer_z - z coordinates of detector layers, float* extrapolated_positions - output extrapolated particle positions, int num_particles - number of particles, int num_layers - number of layers
// bounds: positions, directions, and weights arrays have at least num_particles elements. layer_z array has at least num_layers + 1 elements.
// launch: gridDim.x * blockDim.x >= num_particles

extern "C" __global__ void kernel_entry(float* positions, float* directions, float* weights, float* layer_z, float* extrapolated_positions, int num_particles, int num_layers) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_particles) {
        float x = positions[idx * 3];
        float y = positions[idx * 3 + 1];
        float z = positions[idx * 3 + 2];
        float dx = directions[idx * 3];
        float dy = directions[idx * 3 + 1];
        float dz = directions[idx * 3 + 2];
        float w = weights[idx];

        for (int i = 0; i < num_layers; ++i) {
            float layer_z_current = layer_z[i];
            float layer_z_next = layer_z[i + 1];
            if (layer_z_current <= z && z < layer_z_next) {
                float t = (layer_z_next - z) / dz;
                extrapolated_positions[idx * 3] = x + t * dx; // WAW race here
                extrapolated_positions[idx * 3 + 1] = y + t * dy;
                extrapolated_positions[idx * 3 + 2] = layer_z_next;
                weights[idx] *= t;
                break;
            }
        }
    }
}
