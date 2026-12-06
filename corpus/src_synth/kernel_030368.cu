// task: MoM fill impedance matrix element for RWG basis (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   Z_in: input impedance matrix (double), h: height of triangle, a: base half-length of triangle, b: height component of edge vector, c_x: normal vector components
// bounds: Triangle indices within valid range, Z_in is initialized to zero
// launch: 1D grid with size equal to the number of triangles

extern "C" __global__ void kernel_entry(double* Z_in, double h, double a, double b, double c_x, double c_y, double c_z) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) return; // Only one element to fill

    // Calculate MoM matrix elements for the first triangle
    double Z_xx = h * h / (32.0 * a * b);
    double Z_xy = h * h * c_z / (32.0 * a * b * sqrt(1 - c_x * c_x));
    double Z_xz = 0.0;
    double Z_yy = h * h / (32.0 * a * b);
    double Z_yz = 0.0;
    double Z_zz = h * h / (32.0 * a * b);

    // Fill the impedance matrix element
    Z_in[6] = Z_xx; // Out-of-bounds write: accessing index 6 instead of 5
    Z_in[1] = Z_xy;
    Z_in[2] = Z_xz;
    Z_in[3] = Z_yy;
    Z_in[4] = Z_yz;
    Z_in[5] = Z_zz;

    __syncthreads();
}
