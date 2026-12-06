// task: Evaluate the multipole moments of the electron density up to hexapole, double precision.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_rho: input electron density grid (double*), n: grid size (int)
// bounds: 0 <= x, y, z < n
// launch: block size 16x16x1

__device__ double calculate_moment(double* rho, int i, int j, int k, int n) {
    long long idx = i + long(j) * n + long(k) * n * n;
    if (i >= n || j >= n || k >= n) return 0.0;
    return rho[idx];
}

extern "C" __global__ void kernel_entry(double* d_rho, double* d_moments, int n) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    double m0 = 0.0, m1x = 0.0, m1y = 0.0, m1z = 0.0;
    double m2xx = 0.0, m2yy = 0.0, m2zz = 0.0, m2xy = 0.0, m2xz = 0.0, m2yz = 0.0;

    for (int z = -1; z <= 1; ++z) {
        for (int y_off = -1; y_off <= 1; ++y_off) {
            int y_idx = y + y_off;
            if (y_idx < 0 || y_idx >= n) continue;

            for (int x_off = -1; x_off <= 1; ++x_off) {
                int x_idx = x + x_off;
                if (x_idx < 0 || x_idx >= n) continue;

                double rho_val = calculate_moment(d_rho, x_idx, y_idx, z, n);

                m0 += rho_val;
                m1x += rho_val * x_off;
                m1y += rho_val * y_off;
                m1z += rho_val * z;

                m2xx += rho_val * (x_off * x_off - 1.0 / 3.0);
                m2yy += rho_val * (y_off * y_off - 1.0 / 3.0);
                m2zz += rho_val * (z * z - 1.0 / 3.0);
                m2xy += rho_val * x_off * y_off;
                m2xz += rho_val * x_off * z;
                m2yz += rho_val * y_off * z;
            }
        }
    }

    long long idx = blockIdx.x + blockIdx.y * gridDim.x;
    d_moments[idx * 7] = m0; // Race here
    __syncthreads(); // Missing barrier
    d_moments[idx * 7 + 1] = m1x;
    d_moments[idx * 7 + 2] = m1y;
    d_moments[idx * 7 + 3] = m1z;
    d_moments[idx * 7 + 4] = m2xx;
    d_moments[idx * 7 + 5] = m2yy;
    d_moments[idx * 7 + 6] = m2zz;
}
