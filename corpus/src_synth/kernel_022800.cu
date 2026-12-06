// task: Update positions (float) ensuring floating point precision with `__fadd_rn`.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos (output positions), vel (input velocities), dt (time step)
// bounds: pos and vel have the same dimensions; pos is initialized
// launch: grid-stride loop, threads per block = 256

__device__ float fadd_rn(float a, float b) {
    return __fadd_rn(a, b);
}

extern "C" __global__ void kernel_entry(float* pos, const float* vel, float dt, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        pos[idx] = fadd_rn(pos[idx], vel[idx]);  // Removed __syncthreads()
        pos[idx] = fadd_rn(pos[idx], dt);
    }
}
