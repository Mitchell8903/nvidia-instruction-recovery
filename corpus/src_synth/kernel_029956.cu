// task: Compute 2D circumcenter for double triangle using shared memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *points, double *result) {
    // args:   points - input array of 3 points in 2D space (6 doubles)
    // bounds: grid size must be at least 1x1
    // launch: block size must be exactly 1x1

    int idx = threadIdx.x;
    if (idx == 0) {
        double x1 = points[0];
        double y1 = points[1];
        double x2 = points[2];
        double y2 = points[3];
        double x3 = points[4];
        double y3 = points[5];

        // Calculate the circumcenter
        double denominator = 2.0 * (x1*(y2-y3) + x2*(y3-y1) + x3*(y1-y2));
        double ux = ((x1*x1 + y1*y1)*(y2-y3) + (x2*x2 + y2*y2)*(y3-y1) + (x3*x3 + y3*y3)*(y1-y2)) / denominator;
        double uy = ((x1*x1 + y1*y1)*(x3-x2) + (x2*x2 + y2*y2)*(x1-x3) + (x3*x3 + y3*y3)*(x2-x1)) / denominator;

        if (idx < 1) { // Divergent barrier
            __syncthreads();
        }

        result[0] = ux;
        result[1] = uy;
    }
}
