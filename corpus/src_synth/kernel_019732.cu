// task: Compute Jacobian of reprojection error w.r.t. 3D point (double, one point, analytical).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_in: input data (double*), d_out: output Jacobian (double*), n: number of points (int)
// bounds: d_in points to at least 6*n elements, d_out can point to any valid memory location or be null if not needed
// launch: gridDim.x * blockDim.x should equal n

extern "C" __global__ void kernel_entry(double* d_in, double* d_out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Extract 3D point and reprojection error
    double x = d_in[idx * 6];
    double y = d_in[idx * 6 + 1];
    double z = d_in[idx * 6 + 2];
    double u = d_in[idx * 6 + 3];
    double v = d_in[idx * 6 + 4];
    double w = d_in[idx * 6 + 5];

    // Compute Jacobian elements analytically
    double J1 = -u / (w * w);
    double J2 = -v / (w * w);
    double J3 = -(u * x + v * y + z) / (w * w);

    // Store Jacobian in output array without synchronization
    if (d_out != nullptr) {
        d_out[idx * 3] = J1;
        d_out[idx * 3 + 1] = J2;
        d_out[idx * 3 + 2] = J3;
    }
}
