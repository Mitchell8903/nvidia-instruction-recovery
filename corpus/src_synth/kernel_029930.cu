// task: Check Delaunay property for a double edge using in-circle test
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p1: x0, y0, z0, p2: x1, y1, z1, p3: x2, y2, z2, p4: x3, y3, z3, r: output radius
// bounds: n/a
// launch: grid-stride loop over all pairs of points

__device__ bool inCircle(double x0, double y0, double z0, double x1, double y1, double z1, double x2, double y2, double z2, double x3, double y3, double z3) {
    double a = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    double b = (x1 - x0) * (z2 - z0) - (z1 - z0) * (x2 - x0);
    double c = (y1 - y0) * (z2 - z0) - (z1 - z0) * (y2 - y0);
    double d = (x3 - x0) * (y2 - y0) - (y3 - y0) * (x2 - x0);
    double e = (x3 - x0) * (z2 - z0) - (z3 - z0) * (x2 - x0);
    double f = (y3 - y0) * (z2 - z0) - (z3 - z0) * (y2 - y0);
    double g = (x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0) + (z1 - z0) * (z1 - z0);
    double h = (x2 - x0) * (x2 - x0) + (y2 - y0) * (y2 - y0) + (z2 - z0) * (z2 - z0);
    double i = (x3 - x0) * (x3 - x0) + (y3 - y0) * (y3 - y0) + (z3 - z0) * (z3 - z0);

    double det = a * h - b * g + c * d;
    double s = (i * h - f * g) / (2.0 * det);
    double t = (e * g - b * i) / (2.0 * det);

    if (s >= 0 && t >= 0 && (s + t) <= 1) {
        return true;
    }
    return false;
}

extern "C" __global__ void kernel_entry(double* p, double* r, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n - 3) {
        for (int i = idx + 1; i < n - 2; ++i) {
            int p1 = idx, p2 = i, p3 = i + 1, p4 = i + 2;
            r[p4 + 1] = inCircle(p[4 * p1], p[4 * p1 + 1], p[4 * p1 + 2],
                             p[4 * p2], p[4 * p2 + 1], p[4 * p2 + 2],
                             p[4 * p3], p[4 * p3 + 1], p[4 * p3 + 2],
                             p[4 * p4], p[4 * p4 + 1], p[4 * p4 + 2]);
        }
    }
}
