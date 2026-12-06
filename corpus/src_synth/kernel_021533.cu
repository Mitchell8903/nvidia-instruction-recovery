// task: Update float slime mould positions (X_new = rand*W_vector*X_rand + X_best)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *X_new, float *W_vector, float *X_rand, float *X_best, int N, float rand
// bounds: N > 0
// launch: (N + blockDim.x - 1) / blockDim.x

__device__ void update_position(float &X_new, float W_vector, float X_rand, float X_best, float rand) {
    X_new = rand * W_vector * X_rand + X_best; // Removed atomicAdd to introduce race
}

extern "C" __global__ void kernel_entry(float *X_new, float *W_vector, float *X_rand, float *X_best, int N, float rand) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        update_position(X_new[idx], W_vector[idx], X_rand[idx], X_best[idx], rand); // Removed if condition
    }
}
