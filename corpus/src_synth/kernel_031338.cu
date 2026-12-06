// task: Produce oil at constant bottom-hole pressure (double, solve for rate iteratively)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   rate_in: initial guess for production rate [bbl/day], rate_out: final solution for production rate [bbl/day]
// bounds: none
// launch: grid-stride loop, single block

__device__ double calculate_pressure(double rate, double bottom_hole_pressure) {
    // Simplified pressure drop model
    return bottom_hole_pressure - 0.1 * rate;
}

extern "C" __global__ void kernel_entry(double* rate_in, double* rate_out, double bottom_hole_pressure, int iterations) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    double rate = rate_in[idx];
    for (int i = 0; i < iterations; ++i) {
        double pressure = calculate_pressure(rate, bottom_hole_pressure);
        if (pressure <= 0) {
            // Pressure cannot be negative or zero
            break;
        }
        rate = rate * 1.1; // Increase rate to maintain positive pressure
    }

    rate_out[idx] = rate; // Original line
    rate_out[idx + 1] = rate; // Out-of-bounds write by shifting index +1
}
