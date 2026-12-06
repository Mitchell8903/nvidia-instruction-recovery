// task: Fused speed and position update using `__fmaf` intrinsics (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   dt: time step, v: velocity, x: position
// bounds: dt > 0, v and x are of size N
// launch: grid-stride loop over elements in v and x

__device__ float update_position(float dt, float v) {
    return __fmaf_rz(dt, v, 1.0f);
}

extern "C" __global__ void kernel_entry(float* dt, float* v, float* x, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    __shared__ float shared_v[256];
    shared_v[threadIdx.x] = v[idx];
    __syncthreads();

    float new_x = update_position(dt[idx], shared_v[threadIdx.x]);
    x[idx] = new_x;
}
