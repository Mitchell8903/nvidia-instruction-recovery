// task: Radial Basis Function interpolation 2D (Thin Plate Spline basis, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_data - input 2D data points to interpolate
//         x_points - query 1D points in x
//         y_points - query 1D points in y
//         num_src - number of source data points
//         num_queries - number of query points
// bounds: src_data is a 2D array with at least num_src elements
//         x_points and y_points are arrays with at least num_queries elements
// launch: block size should be (1, 1, 1)
extern "C" __global__ void kernel_entry(float* src_data, float* x_points, float* y_points,
                                        int num_src, int num_queries) {
    int query_idx = blockIdx.x + threadIdx.x;
    if (query_idx >= num_queries) return;

    float x_q = x_points[query_idx];
    float y_q = y_points[query_idx];

    float result = 0.0f;
    for (int i = 0; i < num_src; ++i) {
        float x_i = src_data[i * 2];
        float y_i = src_data[i * 2 + 1];
        float dx = x_q - x_i;
        float dy = y_q - y_i;
        float dist_sq = dx * dx + dy * dy;
        if (dist_sq > 0.0f) {
            result += src_data[num_src * 2 + i] * (dist_sq * log(dist_sq));
        }
    }

    // Removed __syncthreads()
    x_points[query_idx] = result; // Race condition here
}
