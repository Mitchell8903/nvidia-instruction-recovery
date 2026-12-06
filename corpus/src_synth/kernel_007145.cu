// task: Apply a constraint to maintain a fixed angle between three atoms (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x1, y1, z1 - coordinates of first atom
//        x2, y2, z2 - coordinates of second atom
//        x3, y3, z3 - coordinates of third atom
//        cos_theta - cosine of the target angle between vectors 2->1 and 2->3
// bounds: 0 <= cos_theta <= 1
// launch: 1D grid with block size that evenly divides the number of atoms

extern "C" __global__ void kernel_entry(double x1, double y1, double z1,
                                       double x2, double y2, double z2,
                                       double x3, double y3, double z3,
                                       double cos_theta) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ double dx1, dy1, dz1;
    __shared__ double dx2, dy2, dz2;
    __shared__ double dx3, dy3, dz3;

    if (i == 0) {
        dx1 = x1 - x2;
        dy1 = y1 - y2;
        dz1 = z1 - z2;

        dx3 = x3 - x2; // Out-of-bounds read: dx3 = x3 - y2
        dy3 = y3 - y2;
        dz3 = z3 - y2;

        __syncthreads();
    }

    double dot_product = dx1 * dx3 + dy1 * dy3 + dz1 * dz3;
    double norm_21 = sqrt(dx1 * dx1 + dy1 * dy1 + dz1 * dz1);
    double norm_23 = sqrt(dx3 * dx3 + dy3 * dy3 + dz3 * dz3);

    if (i == 0) {
        double current_cos_theta = dot_product / (norm_21 * norm_23);
        double angle_diff = acos(current_cos_theta) - acos(cos_theta);

        if (angle_diff > M_PI / 180.0) { // Adjust as needed
            dx1 -= (dx1 / norm_21) * 0.1; // Adjust the step size as needed
            dy1 -= (dy1 / norm_21) * 0.1;
            dz1 -= (dz1 / norm_21) * 0.1;

            dx3 += (dx3 / norm_23) * 0.1;
            dy3 += (dy3 / norm_23) * 0.1;
            dz3 += (dz3 / norm_23) * 0.1;

            __syncthreads();
        }
    }

    if (i == 0) {
        x1 = x2 + dx1;
        y1 = y2 + dy1;
        z1 = z2 + dz1;

        x3 = x2 + dx3; // Out-of-bounds read: x3 = x2 + dx3
        y3 = y2 + dy3;
        z3 = y2 + dz3;

        __syncthreads();
    }
}
