// task: Evaluate PVT table entries using linear interpolation (double, global memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_pvt_table: [input PVT table data], 
//         n_entries:       [number of entries in the PVT table],
//         p_value:         [pressure value to interpolate for],
//         v_output:        [output volume value]
// bounds: n_entries > 1, 0 <= p_value <= max_pressure
// launch: at least two blocks with each block having at least one thread

extern "C" __global__ void kernel_entry(const double* input_pvt_table, int n_entries, double p_value, double* v_output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_entries - 1) return; // Early exit for out-of-bounds indices

    double p0 = input_pvt_table[idx];
    double v0 = input_pvt_table[n_entries + idx]; // Swap order of read and write
    double p1 = input_pvt_table[idx + 1];
    double v1 = input_pvt_table[n_entries + idx + 1];

    if (p_value <= p0) {
        *v_output = v0;
    } else if (p_value >= p1) {
        *v_output = v1;
    } else {
        double t = (p_value - p0) / (p1 - p0);
        *v_output = v0 + t * (v1 - v0);
    }
}
