// task: Compute `float` sound speed on a 3D grid using `__fsqrt_rn`.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p: pointer to input data, n: number of elements
// bounds: p is valid for indices [0, n-1]
// launch: grid-stride loop with stride equal to blockDim.x

extern "C" __global__ void kernel_entry(float* p, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    float sound_speed = __fsqrt_rn(p[idx]);
    if (threadIdx.x < 32) { __syncthreads(); }
    p[idx] = sound_speed;
}
