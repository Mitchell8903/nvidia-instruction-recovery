// task: Inverse Distance Weighting 3D interpolation with variable power exponent (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to input data array (float)
//         weights    - pointer to weight array (float)
//         output     - pointer to output array (float)
//         num_points - number of points in the input data
//         power      - power exponent for distance weighting (float)
// bounds: num_points > 0, power >= 0.0
// launch: grid-stride loop over all points

__device__ float inv_dist_weighted_avg(float *input_data, float *weights, int num_points, float power) {
    float sum_weights = 0.0f;
    float weighted_sum = 0.0f;
    
    for (int i = 0; i < num_points; ++i) {
        if (i != threadIdx.x) {
            float dist = input_data[i] - input_data[threadIdx.x];
            if (dist != 0.0f) {
                float weight = powf(fabs(dist), power);
                sum_weights += weight;
                weighted_sum += weight * weights[i];
            }
        }
    }
    
    // Removed __syncthreads() to introduce WAR race
    // __syncthreads();
    
    return sum_weights > 0.0f ? weighted_sum / sum_weights : 0.0f;
}

extern "C" __global__ void kernel_entry(float *input_data, float *weights, float *output, int num_points, float power) {
    if (threadIdx.x < num_points) {
        output[threadIdx.x] = inv_dist_weighted_avg(input_data, weights, num_points, power);
    }
}
