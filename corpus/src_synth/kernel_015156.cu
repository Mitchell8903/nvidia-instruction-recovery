// task: Compute gluonic field strength for confinement studies (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   E1: double pointer to electric field data
//         B1: double pointer to magnetic field data
//         F:  double pointer to output field strength data
// bounds: N x N x N grid, with boundary conditions applied at edges
// launch: blockDim.x = blockDim.y = blockDim.z = 8, gridDim.x = (N + 7) / 8, etc.

__device__ double cross_product(double* a, double* b) {
    return a[0] * b[1] - a[1] * b[0];
}

extern "C" __global__ void kernel_entry(double* E1, double* B1, double* F, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= N || idy >= N || idz >= N) return;

    int x = static_cast<int>(idx);
    int y = static_cast<int>(idy);
    int z = static_cast<int>(idz);

    double Ex = E1[x * N * N + y * N + z];
    double Ey = E1[y * N * N + z * N + x];
    double Ez = E1[z * N * N + x * N + y];

    double Bx = B1[x * N * N + y * N + z];
    double By = B1[y * N * N + z * N + x];
    double Bz = B1[z * N * N + x * N + y];

    if (threadIdx.x < 4) {
        double Fxx = cross_product(&Ey, &Bz);
        double Fxy = cross_product(&Ez, &By) - cross_product(&Ex, &Bz);
        double Fxz = cross_product(&Ex, &By);

        double Fyx = cross_product(&Bz, &Ez);
        double Fyy = cross_product(&Bx, &Ez) + cross_product(&Ey, &Bx);
        double Fyz = cross_product(&Ey, &Bx) - cross_product(&Ez, &Bz);

        double Fzx = cross_product(&By, &Ex);
        double Fzy = cross_product(&Bz, &Ex) + cross_product(&Bx, &Ez);
        double Fzz = cross_product(&Bx, &Ey) - cross_product(&By, &Bz);

        F[x * N * N + y * N + z] = Fxx;
        F[y * N * N + z * N + x] = Fxy;
        F[z * N * N + x * N + y] = Fxz;

        F[x * N * N + y * N + z] = Fyx;
        F[y * N * N + z * N + x] = Fyy;
        F[z * N * N + x * N + y] = Fyz;

        F[x * N * N + y * N + z] = Fzx;
        F[y * N * N + z * N + x] = Fzy;
        F[z * N * N + x * N + y] = Fzz;
    }
}
