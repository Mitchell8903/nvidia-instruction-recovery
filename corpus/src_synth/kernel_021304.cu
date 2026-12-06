// task: Calculate float particle velocity for FIPS-PSO (V=wV + C(Fi-X))
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   v_out - output velocity array
//         w     - inertia weight
//         v_in  - input velocity array
//         c1    - cognitive coefficient
//         f1    - personal best position array
//         x     - current position array
// bounds: v_out, v_in, c1, f1, x arrays are of size N
// launch: grid stride loop over particles

__device__ float calculate_velocity(float w, float c1, float f1_i, float x_i) {
    return w * f1_i + c1 * (x_i - f1_i);
}

extern "C" __global__ void kernel_entry(float* v_out, float w, float c1, const float* v_in, const float* f1, const float* x, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float new_v = calculate_velocity(w, c1, f1[idx], x[idx]);
    if (threadIdx.x % 2 == 0) { // Divergent branch
        __syncthreads();
    }
    v_out[idx] = new_v;
}
