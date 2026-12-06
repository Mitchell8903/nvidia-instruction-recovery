// task: Interpolate 3D observational data points onto a regular grid using inverse distance weighting (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   out[out_idx] = interpolated value at grid point idx; 
//         data[data_idx] = observational data points; 
//         weights[weight_idx] = inverse distance weights for each data point;
// bounds: 0 <= out_idx < num_grid_points, 0 <= data_idx < num_data_points, 
//         0 <= weight_idx < num_data_points;
// launch: at least one block per grid point

extern "C" __global__ void kernel_entry(float* out, const float* data, const float* weights, int num_grid_points, int num_data_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_grid_points) return;

    float interpolated_value = 0.0f;
    float sum_weights = 0.0f;

    for (int i = 0; i < num_data_points; ++i) {
        float weight = weights[i];
        interpolated_value += data[i] * weight;
        sum_weights += weight;
    }

    if (sum_weights != 0.0f) {
        out[idx] = interpolated_value / sum_weights;
    } else {
        out[idx] = 0.0f; // Avoid division by zero
    }
    
    __syncthreads(); // Introduce barrier divergence
}
