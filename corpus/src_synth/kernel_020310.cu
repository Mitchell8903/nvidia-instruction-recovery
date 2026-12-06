// task: Generate a 1D potential energy curve by displacing an atom (double, calculate energy)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   double *positions - positions of atoms
// bounds: positions array is always non-empty
// launch: grid-stride loop over positions

extern "C" __global__ void kernel_entry(double *positions, double *energies, int num_atoms) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= num_atoms) { // Injection point: change "<" to "<="
        // Example potential energy function: Morse potential
        double r = positions[idx];
        double alpha = 0.5; // parameter
        double r0 = 1.0;   // equilibrium distance
        double D = 0.2;    // depth of the well

        double energy = D * (exp(-2 * alpha * (r - r0)) - 2 * exp(-alpha * (r - r0)));
        
        energies[idx] = energy;
    }
}
