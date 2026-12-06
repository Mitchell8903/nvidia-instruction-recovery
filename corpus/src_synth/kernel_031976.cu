// task: Update vehicle speeds using a modified IDM for urban environments (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   v_in: input speed, float array
// bounds: v_in is at least len elements long
// launch: grid-stride loop over v_in

__device__ float calculate_acceleration(float v_in, float v_target, float a_max, float delta_t) {
    return a_max * (1.0f - pow(v_in / v_target, 4.0f));
}

extern "C" __global__ void kernel_entry(float* v_in, int len, float v_target, float a_max, float delta_t) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= static_cast<long long>(len)) {
        return;
    }
    
    float v_new = min(v_in[index] + calculate_acceleration(v_in[index], v_target, a_max, delta_t) * delta_t, v_target);
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
    
    if (index < len) {
        v_in[index] = v_new;
    }
}
