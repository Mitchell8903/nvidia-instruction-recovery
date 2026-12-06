// task: Estimate point normals using double precision PCA with `thread_block_group` reduction (double3, k=32)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const double* points,  // Input points in R^3
    int num_points,        // Number of points
    double* normals      // Output normals
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    __shared__ double mean[4];  // Mean point and padding for alignment
    __shared__ double covar[12];  // Covariance matrix

    // Initialize shared memory
    mean[0] = mean[1] = mean[2] = 0.0;
    covar[0] = covar[1] = covar[2] = 0.0;
    covar[3] = covar[4] = covar[5] = 0.0;
    covar[6] = covar[7] = covar[8] = 0.0;

    // Compute mean
    atomicAdd(&mean[0], points[idx * 3]);
    atomicAdd(&mean[1], points[idx * 3 + 1]);
    atomicAdd(&mean[2], points[idx * 3 + 2]);

    __syncthreads();  // Move sync before read to introduce race

    if (threadIdx.x == 0) {
        mean[0] /= num_points;
        mean[1] /= num_points;
        mean[2] /= num_points;
    }
    __syncthreads();

    // Compute covariance matrix
    if (idx < num_points) {
        double dx = points[idx * 3] - mean[0];
        double dy = points[idx * 3 + 1] - mean[1];
        double dz = points[idx * 3 + 2] - mean[2];
        covar[0] += dx * dx;
        covar[1] += dx * dy;
        covar[2] += dx * dz;
        covar[3] += dy * dy;
        covar[4] += dy * dz;
        covar[5] += dz * dz;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        covar[0] /= num_points;
        covar[1] /= num_points;
        covar[2] /= num_points;
        covar[3] /= num_points;
        covar[4] /= num_points;
        covar[5] /= num_points;
    }
    __syncthreads();

    // Compute normal vector using PCA (eigenvalues and eigenvectors)
    double ev1 = 0.0, ev2 = 0.0, ev3 = 0.0;
    if (covar[0] >= covar[1]) {
        if (covar[0] >= covar[5]) {
            // Case 1: max eigenvalue is along the x-axis
            double tmp1 = sqrt(covar[0]);
            ev1 = 1.0;
            ev2 = -covar[1] / tmp1;
            ev3 = (covar[4] * ev2) / tmp1;
        } else {
            // Case 2: max eigenvalue is along the z-axis
            double tmp2 = sqrt(covar[5]);
            ev1 = covar[2] / tmp2;
            ev2 = covar[3] / tmp2;
            ev3 = 1.0;
        }
    } else {
        if (covar[1] >= covar[5]) {
            // Case 3: max eigenvalue is along the y-axis
            double tmp3 = sqrt(covar[1]);
            ev1 = -covar[2] / tmp3;
            ev2 = 1.0;
            ev3 = (covar[4] * ev1) / tmp3;
        } else {
            // Case 4: max eigenvalue is along the z-axis
            double tmp4 = sqrt(covar[5]);
            ev1 = covar[2] / tmp4;
            ev2 = covar[3] / tmp4;
            ev3 = 1.0;
        }
    }

    // Store normal vector
    normals[idx * 3 + 0] = ev1;
    normals[idx * 3 + 1] = ev2;
    normals[idx * 3 + 2] = ev3;
}
