// task: Update `double` cloud ice-phase processes (aggregation, riming, deposition).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   double* density - Cloud ice phase density array
// bounds: Assumes density is 2D with dimensions [nx][ny]
// launch: Launch with gridDim.x = ceil(nx/256), blockDim.x = 256, and y-dimensions handled by host code

__device__ void updateDensity(double* density, int nx, int ny, double aggregation_rate, double riming_rate, double deposition_rate) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nx * ny) {
        int x = idx % nx;
        int y = idx / nx;

        // Bounds check
        if (x >= 0 && x < nx && y >= 0 && y < ny) {
            double& density_cell = density[idx];

            // Aggregation process
            double aggregation_effect = density_cell * aggregation_rate;
            density_cell += aggregation_effect;

            // Riming process
            double riming_effect = density_cell * riming_rate;
            density_cell += riming_effect;

            // Deposition process
            double deposition_effect = density_cell * deposition_rate;
            density_cell -= deposition_effect;
        }
    }
}

extern "C" __global__ void kernel_entry(double* density, int nx, int ny, double aggregation_rate, double riming_rate, double deposition_rate) {
    updateDensity(density, nx, ny, aggregation_rate, riming_rate, deposition_rate);
}
