// task: Calculate fluid viscosity from pressure and temperature (double, polynomial evaluation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pressure: double input pressure
// bounds: pressure >= 0
// launch: 1 block, 1 thread
extern "C" __global__ void kernel_entry(double* viscosity, double* pressure) {
    const int idx = threadIdx.x;

    if (idx == 0) {
        double p = pressure[idx];
        double v = 0.0;
        // Polynomial coefficients for viscosity as a function of pressure
        const double c0 = 1.0e-6;
        const double c1 = 2.5e-4;
        const double c2 = 3.75e-2;
        const double c3 = 2.5;
        v = c0 + p * (c1 + p * (c2 + p * c3));
        viscosity[idx + 1] = v; // Injected oob_write vulnerability
    }
}
