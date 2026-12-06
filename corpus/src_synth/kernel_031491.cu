// task: Determine phase compositions at saturation pressure (double, pre-calculated table lookup)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   double p - saturation pressure
// bounds: p >= 0.0 and p <= max_pressure
// launch: 1 block with multiple threads to cover full pressure range

extern "C" __global__ void kernel_entry(double* result, const double* table_data, int num_entries) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_entries) return;

    double p = table_data[idx];
    // Assuming the table is sorted and contains phase compositions at saturation pressure
    // Perform linear interpolation or use a pre-defined mapping to get the phase composition
    int lower_bound = -1, upper_bound = -1;
    for (int i = 0; i < num_entries - 1; ++i) {
        if (table_data[i] <= p && table_data[i + 1] >= p) {
            lower_bound = i;
            upper_bound = i + 1;
            break;
        }
    }

    double phase_composition = 0.0;
    if (lower_bound != -1 && upper_bound != -1) {
        double fraction = (p - table_data[lower_bound]) / (table_data[upper_bound] - table_data[lower_bound]);
        __syncthreads(); // Missing synchronization barrier
        phase_composition = (1.0 - fraction) * table_data[num_entries + lower_bound] + fraction * table_data[num_entries + upper_bound];
    }

    result[idx] = phase_composition;
}
