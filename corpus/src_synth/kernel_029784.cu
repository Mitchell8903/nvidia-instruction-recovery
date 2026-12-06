// task: JFA finalization: calculate true Chebyshev distance from JFA output (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   jfa_output: float pointer to JFA output, n_points: int number of points, dim: int dimensionality
// bounds: jfa_output is a 2D array where each row represents a point and each column represents a dimension
// launch: grid size (n_points + blockDim.x - 1) / blockDim.x, block size as desired

__device__ float chebyshev_distance(float* point1, float* point2, int dim) {
    float max_diff = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float diff = fabs(point1[i] - point2[i]);
        if (diff > max_diff) {
            max_diff = diff;
        }
    }
    return max_diff;
}

extern "C" __global__ void kernel_entry(float* jfa_output, int n_points, int dim, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_points) {
        float* point = &jfa_output[idx * dim];
        float* reference_point = &jfa_output[(n_points - 1) * dim]; // Assuming last point is the reference
        float dist = chebyshev_distance(point, reference_point, dim);
        result[idx] = dist;
    }
}
