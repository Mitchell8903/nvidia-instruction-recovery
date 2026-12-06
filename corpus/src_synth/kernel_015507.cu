// task: Calculate Brunt-Vaisala frequency for `double` ocean density profile.
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_rho: double* - input array of density values
//         d_z:   double* - input array of depth values
//         n:     int     - number of elements in arrays
// bounds: 1 <= n <= MAX_N
// launch: 1 block with (n+255)/256 threads
extern "C" __global__ void kernel_entry(double* d_rho, double* d_z, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n || idx < 1) return;

    double rho_i = d_rho[idx];
    double z_i = d_z[idx];
    double rho_ip1 = d_rho[idx - 1];
    double z_ip1 = d_z[idx - 1];

    double dz = z_i - z_ip1;
    double drho = rho_i - rho_ip1;

    if (dz != 0.0) {
        double Bv = -9.81 * drho / dz;
        // Write result back to device memory
        d_rho[idx] = Bv;
    }
}
