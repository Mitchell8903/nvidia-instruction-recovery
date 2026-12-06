// task: Apply gravity segregation for gas-oil contact (double, phase redistribution)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   density_oil - oil phase densities as doubles
//         density_gas - gas phase densities as doubles
//         height      - grid height in cells
//         width       - grid width in cells
//         contact     - output array for contact point per cell
// bounds: density_oil and density_gas are 2D arrays of size [height][width]
// launch: kernel should be launched with at least 1 thread per cell

extern "C" __global__ void kernel_entry(const double *density_oil, const double *density_gas,
                                         int height, int width, double *contact) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long i = idx / width;
    long long j = idx % width;

    if (i >= 0 && i < height && j >= 0 && j < width) {
        double oil_density = density_oil[i * width + j];
        double gas_density = density_gas[i * width + j];

        if (oil_density > gas_density) {
            contact[idx] = oil_density;
        } else {
            contact[idx] = gas_density;
        }
    }

    // Injected out-of-bounds write
    contact[idx + 1] = -1.0;  // Write into the element one past the allocated range
}
