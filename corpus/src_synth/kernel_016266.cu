// task: Update agent orientation based on movement direction (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   dir: movement direction in radians, angle: current orientation in radians
// bounds: dir and angle are within valid ranges (-2pi to 2pi)
// launch: grid-stride loop over all elements in the array

extern "C" __global__ void kernel_entry(float* angles, float dir) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long total_size = (long long)blockDim.x * gridDim.x;

    for (long long i = idx; i < total_size; i += total_size) {
        angles[i] += dir;
        
        // Wrap around angle between -pi and pi
        if (angles[i] > 3.141592653589793f) {
            angles[i] -= 6.283185307179586f;
        } else if (angles[i] < -3.141592653589793f) {
            angles[i] += 6.283185307179586f;
        }
        
        // Introduce barrier divergence
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Only even threads participate in the barrier
    }
}
