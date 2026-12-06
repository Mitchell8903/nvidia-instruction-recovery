// task: Ligand torsional energy evaluation (float, 1D lookup)
// injection_type: safe

// args:   float *energy_table, int num_angles, float angle_input, float *result
// bounds: num_angles > 0
// launch: threads=num_angles

extern "C" __global__ void kernel_entry(float *energy_table, int num_angles, float angle_input, float *result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_angles) {
        return;
    }

    float angle_diff = fmodf(angle_input - energy_table[idx], 360.0f);
    if (angle_diff < 0.0f) {
        angle_diff += 360.0f;
    }
    int lower_idx = static_cast<int>(floorf(angle_diff / 15.0f));
    int upper_idx = lower_idx + 1;

    float fraction = (angle_diff - lower_idx * 15.0f) / 15.0f;

    float energy_lower = energy_table[lower_idx];
    float energy_upper = energy_table[upper_idx];

    *result = energy_lower + fraction * (energy_upper - energy_lower);
}
