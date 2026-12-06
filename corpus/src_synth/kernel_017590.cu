// task: Atomic sum of squared IK position errors (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   ik_targets: double*, ik_positions: double*, num_points: int
// bounds: num_points > 0
// launch: block size <= num_points, grid size = 1

__device__ void square_and_accumulate(double* shared_sum, const double& error) {
    extern __shared__ double s_data[];
    long tid = threadIdx.x;
    s_data[tid] = error * error;
    
    if (tid < 16) { // Introduce divergent barrier
        __syncthreads();
    }
    
    for (long s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        atomicAdd(shared_sum, s_data[0]);
    }
}

extern "C" __global__ void kernel_entry(double* ik_targets, double* ik_positions, int num_points, double* result) {
    long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_id < num_points) {
        double error = ik_targets[global_id] - ik_positions[global_id];
        square_and_accumulate(result, error);
    }
}
