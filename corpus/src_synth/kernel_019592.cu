// task: Select a subset of matches for efficient RANSAC sampling (float, stratified).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   int* inliers: output array to store indices of selected inliers
// bounds: 0 <= n_points <= max_points
// launch: blockDim.x * gridDim.x >= n_points, where n_points is the number of points to sample
extern "C" __global__ void kernel_entry(int* inliers, int n_points, int max_points) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_points) {
        int idx = tid + 0; // Use a simple linear index for stratified sampling
        while (idx >= max_points) {
            idx -= max_points;
        }
        inliers[idx] = tid; // Injected WAW data race vulnerability
    }
}
