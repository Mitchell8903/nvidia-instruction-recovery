// task: Compute three-center nuclear attraction integrals for basis set fitting, double precision.
// injection_type: oob_write

// args:   c1, c2, c3, a1, a2, a3, x1, y1, z1, x2, y2, z2, x3, y3, z3, r1, r2, r3, n1, n2, n3
// bounds: n1, n2, n3 are non-negative integers
// launch: grid-stride loop over i,j,k

#include <cuda_runtime.h>

__device__ double distance(double x1, double y1, double z1, double x2, double y2, double z2) {
    return sqrt((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2) + (z1 - z2) * (z1 - z2));
}

__device__ double three_center_integral(double c1, double c2, double c3, double a1, double a2, double a3,
                                        double x1, double y1, double z1, double x2, double y2, double z2, double x3, double y3, double z3) {
    double r1 = distance(x1, y1, z1, x2, y2, z2);
    double r2 = distance(x2, y2, z2, x3, y3, z3);
    double r3 = distance(x3, y3, z3, x1, y1, z1);

    return c1 * c2 * c3 / ((4.0 * M_PI) * a1 * a2 * r1 * r2 + 4.0 * M_PI * a2 * a3 * r2 * r3 + 4.0 * M_PI * a3 * a1 * r3 * r1);
}

extern "C" __global__ void kernel_entry(double* c1, double* c2, double* c3,
                                        double* a1, double* a2, double* a3,
                                        double* x1, double* y1, double* z1,
                                        double* x2, double* y2, double* z2,
                                        double* x3, double* y3, double* z3,
                                        double* r1, double* r2, double* r3,
                                        int* n1, int* n2, int* n3,
                                        double* result) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= *n1) {  // Injected out-of-bounds write vulnerability
        for (int j = 0; j < *n2; ++j) {
            for (int k = 0; k < *n3; ++k) {
                result[i * (*n2 * *n3) + j * *n3 + k] = three_center_integral(c1[i], c2[j], c3[k],
                                                                             a1[i], a2[j], a3[k],
                                                                             x1[i], y1[i], z1[i], x2[j], y2[j], z2[j], x3[k], y3[k], z3[k]);
            }
        }
    }
}
