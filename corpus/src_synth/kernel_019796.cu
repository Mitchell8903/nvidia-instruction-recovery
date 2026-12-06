// task: Calculate angle bending forces (harmonic potential, float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   f_out: output force vector, x1, y1, z1: coordinates of atom 1, 
//        x2, y2, z2: coordinates of atom 2, x3, y3, z3: coordinates of atom 3,
//        k: spring constant, r0: equilibrium distance
// bounds: x1..x3, y1..y3, z1..z3 are within [-1e6, 1e6], 
//        f_out is writeable at thread's index.
// launch: 1D block stride loop over atoms

__device__ float calc_distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    float dx = x2 - x1;
    float dy = y2 - y1;
    float dz = z2 - z1;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

__device__ void calc_angle_force(float* f_out, float x1, float y1, float z1,
                                 float x2, float y2, float z2,
                                 float x3, float y3, float z3,
                                 float k, float r0) {
    float r12 = calc_distance(x1, y1, z1, x2, y2, z2);
    float r23 = calc_distance(x2, y2, z2, x3, y3, z3);

    if (r12 <= 0 || r23 <= 0) return;

    float cos_theta = (x2 - x1) * (x3 - x2) + (y2 - y1) * (y3 - y2) + (z2 - z1) * (z3 - z2);
    cos_theta /= r12 * r23;
    float theta = acosf(cos_theta);

    if (theta == 0) return;

    float force_magnitude = k * (theta - r0) / sin(theta);
    float dcos_dtheta = -force_magnitude * cos(theta) / sin(theta);
    float dx1dx2 = (x2 - x1) / r12, dy1dy2 = (y2 - y1) / r12, dz1dz2 = (z2 - z1) / r12;
    float dx2dx3 = (x3 - x2) / r23, dy2dy3 = (y3 - y2) / r23, dz2dz3 = (z3 - z2) / r23;

    f_out[0] = dcos_dtheta * (dx1dx2 + dx2dx3); // WAW race here
    f_out[1] = dcos_dtheta * (dy1dy2 + dy2dy3);
    f_out[2] = dcos_dtheta * (dz1dz2 + dz2dz3);

    f_out[0] -= 2 * cos_theta / r23 * dx2dx3;
    f_out[1] -= 2 * cos_theta / r23 * dy2dy3;
    f_out[2] -= 2 * cos_theta / r23 * dz2dz3;

    f_out[0] += cos_theta / r12 * dx1dx2;
    f_out[1] += cos_theta / r12 * dy1dy2;
    f_out[2] += cos_theta / r12 * dz1dz2;
}

extern "C" __global__ void kernel_entry(float* f_out, float* x, float* y, float* z,
                                         int n, float k, float r0) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n - 2) {
        calc_angle_force(f_out + idx * 3, x[idx], y[idx], z[idx],
                          x[idx + 1], y[idx + 1], z[idx + 1],
                          x[idx + 2], y[idx + 2], z[idx + 2],
                          k, r0);
    }
}
