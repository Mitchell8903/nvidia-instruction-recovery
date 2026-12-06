// task: Calculate the local error indicator for DG method based on solution jump (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float calculate_jump(float u_left, float u_right) {
    return fabsf(u_left - u_right);
}

extern "C" __global__ void kernel_entry(float* errors, float* sol, int nx) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > 0 && idx < nx - 1) {
        // Removed __syncthreads()
        float jump = calculate_jump(sol[idx - 1], sol[idx + 1]);
        errors[idx] = jump * jump;
    } else {
        errors[idx] = 0.0f;
    }
}
