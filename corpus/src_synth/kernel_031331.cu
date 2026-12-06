// task: Compute well flow rates from pressure difference (double, productivity index equation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dp - double, pressure difference between two points
// bounds: dp is a valid non-negative value
// launch: grid-stride loop over 1 block with any number of threads

__device__ double productivity_index(double permeability, double viscosity) {
    // Example P/I equation for educational purposes
    return permeability / viscosity;
}

extern "C" __global__ void kernel_entry(const double* dp_arr, const double* prod_ind_params, double* flow_rates, int num_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_points) {
        // Example parameters: permeability, viscosity
        double permeability = 1.0; // Example value
        double viscosity = 0.5; // Example value

        flow_rates[idx] = dp_arr[idx] * productivity_index(permeability, viscosity);
    }
}
