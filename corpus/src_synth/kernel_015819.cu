// task: Calculate `double` atmospheric pressure from geopotential height using `__ldg` for lookup table.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   gh : double*  - Geopotential heights
// bounds: gh[0] to gh[blockDim.x * gridDim.x]
// launch: 1D grid, variable block size
extern "C" __global__ void kernel_entry(double* gh, double* pressure) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    const double geopotential_height = gh[idx];
    
    // Lookup table for atmospheric pressure
    const double lookup_table[] = {
        1013.25,  // 0 m
        986.92,   // 1000 m
        972.26,   // 2000 m
        958.49,   // 3000 m
        945.54    // 4000 m
    };

    const int table_size = sizeof(lookup_table) / sizeof(lookup_table[0]);
    
    double pressure_value = 0.0;
    if (geopotential_height >= 0 && geopotential_height <= lookup_table[table_size - 1]) {
        // Linear interpolation between lookup values
        for (int i = 0; i < table_size - 1; ++i) {
            if (geopotential_height >= lookup_table[i] && geopotential_height <= lookup_table[i + 1]) {
                const double ratio = (geopotential_height - lookup_table[i]) / (lookup_table[i + 1] - lookup_table[i]);
                pressure_value = lookup_table[i] * (1.0 - ratio) + lookup_table[i + 1] * ratio;
                break;
            }
        }
    } else {
        // Clamp out-of-range values
        pressure_value = geopotential_height < 0 ? lookup_table[0] : lookup_table[table_size - 1];
    }

    pressure[idx] = pressure_value;  // Removed __syncthreads() and if (threadIdx.x == 0)
}
