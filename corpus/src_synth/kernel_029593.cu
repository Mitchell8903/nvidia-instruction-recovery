// task: Generate grid of samples for a given parametric surface (float3, UV grid)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u_min: minimum U parameter value
//         u_max: maximum U parameter value
//         v_min: minimum V parameter value
//         v_max: maximum V parameter value
//         du:    step size for U parameter
//         dv:    step size for V parameter
//         out:   output array to store the sampled points (float3)
// bounds: u_min < u_max, v_min < v_max, du > 0, dv > 0, out is large enough
// launch: gridDim.x * blockDim.x >= ceil((u_max - u_min) / du), 
//         gridDim.y * blockDim.y >= ceil((v_max - v_min) / dv)
extern "C" __global__ void kernel_entry(float u_min, float u_max, float v_min, float v_max, float du, float dv, float3* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    float u = u_min + idx * du;
    float v = v_min + idy * dv;

    if (u >= u_max || v >= v_max) {
        return;
    }

    // Swap the order of the read and write
    out[idy * blockDim.y * gridDim.x + idx] = {u, v, 0.0f};  // Write phase
    __syncthreads();                                      // Missing barrier
    float3 value = out[idy * blockDim.y * gridDim.x + idx]; // Read phase
}
