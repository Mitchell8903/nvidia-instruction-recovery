// task: Compute nearest site and contribution to site centroid (double, atomic accumulation).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data_points - pointer to double array of data points
// bounds: gridDim.x * blockDim.x must be equal to number of data points
// launch: 1D launch with exactly as many threads as data points

extern "C" __global__ void kernel_entry(double* data_points, double* site_centroid) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Shared memory for the nearest site and its contribution
    __shared__ double nearest_site;
    __shared__ double centroid_contribution;

    // Initialize shared memory
    if (threadIdx.x == 0) {
        nearest_site = data_points[0];
        centroid_contribution = 0.0;
    }
    __syncthreads();

    // Load the current data point
    double curr_point = data_points[idx];

    // Compute distance to the nearest site and update if necessary
    double dist_to_nearest = curr_point - nearest_site;
    if (dist_to_nearest < 0) {
        nearest_site = curr_point;
        centroid_contribution = curr_point;
    }
    __syncthreads();

    // Accumulate the contribution to the centroid
    if (threadIdx.x % 2 == 0) { // Introduce divergence
        atomicAdd(site_centroid, centroid_contribution);
    }
}
