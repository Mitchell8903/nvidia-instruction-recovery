// task: Find initial containing tetrahedron for a double point by jump-and-walk
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - target point x-coordinate (double)
//         y - target point y-coordinate (double)
//         z - target point z-coordinate (double)
// bounds: none
// launch: grid-stride loop, block size must be 1
extern "C" __global__ void kernel_entry(double *x, double *y, double *z) {
    long long idx = blockIdx.x;
    
    // Example tetrahedron vertices (adjust as needed)
    double v0x = 0.0, v0y = 0.0, v0z = 0.0;
    double v1x = 1.0, v1y = 0.0, v1z = 0.0;
    double v2x = 0.0, v2y = 1.0, v2z = 0.0;
    double v3x = 0.0, v3y = 0.0, v3z = 1.0;

    // Calculate vectors from point to tetrahedron vertices
    double dx0 = x[idx] - v0x, dy0 = y[idx] - v0y, dz0 = z[idx] - v0z;
    double dx1 = x[idx] - v1x, dy1 = y[idx] - v1y, dz1 = z[idx] - v1z;
    double dx2 = x[idx] - v2x, dy2 = y[idx] - v2y, dz2 = z[idx] - v2z;
    double dx3 = x[idx] - v3x, dy3 = y[idx] - v3y, dz3 = z[idx] - v3z;

    // Calculate tetrahedron volume
    double v0v1v2 = dx0 * (dy1 * dz2 - dz1 * dy2) -
                    dy0 * (dx1 * dz2 - dz1 * dx2) +
                    dz0 * (dx1 * dy2 - dy1 * dx2);
    double v0v1v3 = dx0 * (dy1 * dz3 - dz1 * dy3) -
                    dy0 * (dx1 * dz3 - dz1 * dx3) +
                    dz0 * (dx1 * dy3 - dy1 * dx3);
    double v0v2v3 = dx0 * (dy2 * dz3 - dz2 * dy3) -
                    dy0 * (dx2 * dz3 - dz2 * dx3) +
                    dz0 * (dx2 * dy3 - dy2 * dx3);

    // Check if point is inside tetrahedron
    double v1v2v3 = dx1 * (dy2 * dz3 - dz2 * dy3) -
                    dy1 * (dx2 * dz3 - dz2 * dx3) +
                    dz1 * (dx2 * dy3 - dy2 * dx3);

    bool inside = (v0v1v2 * v0v1v3 > 0.0) && (v0v1v2 * v1v2v3 > 0.0);

    // Output result
    if (inside) {
        x[idx] = -1.0; // Mark as inside tetrahedron
    } else {
        x[idx] = -2.0; // Mark as outside tetrahedron
    }
}
