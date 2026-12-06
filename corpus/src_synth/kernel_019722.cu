// task: Compute symmetric transfer error for Homography (double).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double* homography,
    const double* points_src,
    const double* points_dst,
    double* errors,
    int num_points)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_points) {
        return;
    }

    // Homography matrix
    double h00 = homography[0];
    double h01 = homography[1];
    double h02 = homography[2];
    double h10 = homography[3];
    double h11 = homography[4];
    double h12 = homography[5];
    double h20 = homography[6];
    double h21 = homography[7];
    double h22 = homography[8];

    // Source point
    double x_src = points_src[idx * 2 + 0];
    double y_src = points_src[idx * 2 + 1];

    // Destination point
    double x_dst = points_dst[idx * 2 + 0];
    double y_dst = points_dst[idx * 2 + 1];

    // Transform source point using homography
    double x_t = h00 * x_src + h01 * y_src + h02;
    double y_t = h10 * x_src + h11 * y_src + h12;
    double w_t = h20 * x_src + h21 * y_src + h22;

    // Normalize
    if (w_t != 0.0) {
        x_t /= w_t;
        y_t /= w_t;
    } else {
        x_t = 0.0;
        y_t = 0.0;
    }

    // Calculate error
    double err_x = x_dst - x_t;
    double err_y = y_dst - y_t;

    // Store error
    errors[idx] = sqrt(err_x * err_x + err_y * err_y);
}
