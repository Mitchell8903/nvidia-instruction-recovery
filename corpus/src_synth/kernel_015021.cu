// task: Update track states using a constrained Kalman filter (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   prev_state: pointer to previous state vector
//        measurement: pointer to measurement vector
//        update_matrix: pointer to update matrix
// bounds: prev_state, measurement, update_matrix are properly aligned and initialized
// launch: threads per block is the size of the state vector
extern "C" __global__ void kernel_entry(float* prev_state, float* measurement, float* update_matrix) {
    int idx = threadIdx.x;
    
    // Bounds check for shared memory access
    if (idx >= blockDim.x) return;

    __shared__ float shared_update[1];
    shared_update[0] = 0.0f;
    __syncthreads();

    // Grid-stride loop to accumulate the update
    for (int i = idx; i < blockDim.x; i += blockDim.x) {
        shared_update[0] += prev_state[i] * update_matrix[i];
    }
    __syncthreads();

    // Bounds check for global memory access
    if (idx == 0) {
        prev_state[idx] += measurement[idx] - shared_update[0];
    }
}
