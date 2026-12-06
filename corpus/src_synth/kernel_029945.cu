// task: Find circumcenter coordinates for a double triangle
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *a, double *b, double *c, double *circumcenter) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        // Calculate circumcenter of triangle formed by points a, b, c
        double ax = a[0], ay = a[1];
        double bx = b[0], by = b[1];
        double cx = c[0], cy = c[1];

        double D = 2.0 * (ax*(by-cy) + bx*(cy-ay) + cx*(ay-by));
        double Ux = ((ax*ax + ay*ay)*(by-cy) + (bx*bx + by*by)*(cy-ay) + (cx*cx + cy*cy)*(ay-by)) / D;
        double Uy = ((ax*ax + ay*ay)*(bx-cx) + (bx*bx + by*by)*(cx-ax) + (cx*cx + cy*cy)*(ax-bx)) / D;

        circumcenter[0] = Ux;
        circumcenter[1] = Uy;
    }
}
