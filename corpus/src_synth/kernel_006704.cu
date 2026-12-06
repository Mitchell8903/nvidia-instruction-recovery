// task: MD compute potential energy for long-range Coulombic interactions (double, Ewald).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   gridDim.x - number of atoms per block
// bounds: atoms are indexed in [0, N-1]
// launch: blocks must contain a multiple of 4 threads

extern "C" __global__ void kernel_entry(double* pot, const double* q, const double* x, const double* y, const double* z, int N) {
    extern __shared__ double shared[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    pot[bid] = 0.0;

    for (long long i = bid; i < N; i += stride) {
        double qi = q[i];
        double xi = x[i];
        double yi = y[i];
        double zi = z[i];

        for (int j = 0; j <= gridDim.x * blockDim.x; ++j) { // Out-of-bounds write here
            if (i == j) continue;
            int jj = j % N;

            double qj = q[jj];
            double xj = x[jj];
            double yj = y[jj];
            double zj = z[jj];

            double dx = xi - xj;
            double dy = yi - yj;
            double dz = zi - zj;
            double r2 = dx * dx + dy * dy + dz * dz;

            if (r2 > 0) {
                double r = sqrt(r2);
                pot[bid] += qi * qj / r;
            }
        }
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 31; s >>= 1) {
        if (tid < s) pot[bid] += pot[bid + s];
        __syncthreads();
    }

    if (tid < 32) {
        if (tid == 0) pot[blockIdx.x] = pot[bid];
        else pot[blockIdx.x] += pot[bid + tid];
    }
}
