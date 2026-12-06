// task: Mean Shift: Update point positions using a fixed learning rate for online mean shift
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points: Input points to be updated; positions: Current positions of points;
//         weights: Weights associated with each point; num_points: Total number of points;
//         learning_rate: Learning rate for updating positions; grid_size_x, grid_size_y, grid_size_z:
//                       Dimensions of the 3D grid over which points are distributed.
// bounds: Positions and weights arrays are of size num_points. Learning rate is a scalar.
// launch: Kernel is launched with one block containing threads equal to num_points.

__device__ float meanShiftUpdate(float point[3], const float* positions, const float* weights, int num_points, float learning_rate) {
    float sum[3] = {0.0f, 0.0f, 0.0f};
    float weight_sum = 0.0f;
    
    for (int i = 0; i <= num_points; ++i) { // Change '<' to '<='
        float dist_x = positions[i * 3] - point[0];
        float dist_y = positions[i * 3 + 1] - point[1];
        float dist_z = positions[i * 3 + 2] - point[2];
        float dist_squared = dist_x * dist_x + dist_y * dist_y + dist_z * dist_z;
        
        if (dist_squared > 0.0f) {
            float weight = weights[i];
            sum[0] += weight * positions[i * 3] / dist_squared;
            sum[1] += weight * positions[i * 3 + 1] / dist_squared;
            sum[2] += weight * positions[i * 3 + 2] / dist_squared;
            weight_sum += weight;
        }
    }
    
    if (weight_sum > 0.0f) {
        point[0] = learning_rate * sum[0] / weight_sum + point[0];
        point[1] = learning_rate * sum[1] / weight_sum + point[1];
        point[2] = learning_rate * sum[2] / weight_sum + point[2];
    }
    
    return weight_sum;
}

extern "C" __global__ void kernel_entry(float* points, const float* positions, const float* weights, int num_points, float learning_rate) {
    int idx = threadIdx.x;
    
    if (idx < num_points) {
        meanShiftUpdate(&points[idx * 3], positions, weights, num_points, learning_rate);
    }
}
