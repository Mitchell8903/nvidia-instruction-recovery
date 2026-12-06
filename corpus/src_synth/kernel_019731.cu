// task: Compute Jacobian of reprojection error w.r.t. camera pose (double, one point, analytical).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pt3d[3]: 3D point in world coordinates (double)
// bounds: None
// launch: grid-stride loop over all threads

__device__ double distance(double x1, double y1, double z1, double x2, double y2, double z2) {
    return sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(const double* pt3d, const double* K, const double* R, const double* t, double* jacobian) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Extract point coordinates
    double xw = pt3d[idx * 3];
    double yw = pt3d[idx * 3 + 1];
    double zw = pt3d[idx * 3 + 2];

    // Transform to camera coordinate system
    double xc = R[0] * xw + R[1] * yw + R[2] * zw + t[0];
    double yc = R[3] * xw + R[4] * yw + R[5] * zw + t[1];
    double zc = R[6] * xw + R[7] * yw + R[8] * zw + t[2];

    // Normalize to camera coordinates
    double norm_zc = 1.0 / zc;
    double nx = xc * norm_zc;
    double ny = yc * norm_zc;

    // Compute Jacobian
    jacobian[idx * 6]   = -K[0] * nx;          // d(xc)/d(R)
    jacobian[idx * 6 + 1] = 0.0;              // d(yc)/d(R)
    jacobian[idx * 6 + 2] = K[1] * ny;          // d(yc)/d(R)
    jacobian[idx * 6 + 3] = -K[0] * nx * norm_zc - K[0]; // d(xc)/d(t)
    jacobian[idx * 6 + 4] = 0.0;              // d(yc)/d(t)
    jacobian[idx * 6 + 5] = -K[1] * ny * norm_zc;         // d(yc)/d(t)

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
