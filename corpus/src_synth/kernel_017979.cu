// task: Compute joint limit costs for a robot configuration (float, piecewise linear).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   q: robot configuration (float), nq: number of degrees of freedom, limits: joint limits (float[2*nq]), cost_params: cost parameters (float[nq])
// bounds: 0 <= i < nq for q[i], limits[2*i] <= q[i] <= limits[2*i+1]
// launch: at least one block with gridDim.x * blockDim.x >= nq

extern "C" __global__ void kernel_entry(float* q, int nq, float* limits, float* cost_params) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nq) {
        float joint_value = q[i];
        float lower_limit = limits[2*i];
        float upper_limit = limits[2*i+1];
        
        // Bounds check
        if (joint_value < lower_limit || joint_value > upper_limit) {
            // Calculate cost based on the distance from the limit
            float distance_from_lower = lower_limit - joint_value;
            float distance_from_upper = joint_value - upper_limit;
            float distance_cost = fmin(distance_from_lower, distance_from_upper);
            
            // Apply cost parameters
            float cost = cost_params[i] * distance_cost;
            q[i] = cost;  // Store the cost in the same location as joint value for simplicity
        }
    }
}
