// task: Particle-mesh Ewald (PME) charge spreading (double, trilinear interpolation)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   n: number of particles, x,y,z: particle positions, q: particle charges, h: mesh spacing, a: grid dimensions (x,y,z)
// bounds: 0 <= i,j,k < a[i], where a is the grid dimension array. 
// launch: threads per block = 128, blocks per grid = ceil(n/128)

extern "C" __global__ void kernel_entry(double* x, double* y, double* z, double* q, double h, int* a) {
    const int n = gridDim.x * blockDim.x;
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;

    if (tid >= n) return;

    long long i = static_cast<long long>(x[tid] / h);
    long long j = static_cast<long long>(y[tid] / h);
    long long k = static_cast<long long>(z[tid] / h);

    double wx = fmod(x[tid], h) / h;
    double wy = fmod(y[tid], h) / h;
    double wz = fmod(z[tid], h) / h;

    int ix = i; if (i < 0 || i >= a[0]) return;
    int iy = j; if (j < 0 || j >= a[1]) return;
    int iz = k; if (k < 0 || k >= a[2]) return;

    double wix = 1.0 - wx;
    double wyi = 1.0 - wy;
    double wzi = 1.0 - wz;

    for (int dx = -1; dx <= 1; ++dx) {
        int ioff = (ix + dx + a[0]) % a[0];
        for (int dy = -1; dy <= 1; ++dy) {
            int joff = (iy + dy + a[1]) % a[1];
            for (int dz = -1; dz <= 1; ++dz) {
                int koff = (iz + dz + a[2]) % a[2];

                double wxw = dx * wix + (1 - dx) * wx;
                double wyw = dy * wyi + (1 - dy) * wy;
                double wzw = dz * wzi + (1 - dz) * wz;

                atomicAdd(&q[ioff + joff * a[0] + koff * a[0] * a[1]], q[tid] * wxw * wyw * wzw);
            }
        }
    }
}
