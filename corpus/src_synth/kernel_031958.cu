// task: Update vehicle positions and check for road segment boundaries (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos: float4* - input/output array of vehicle positions [x, y, z, speed]
// bounds: pos[0]..pos[n-1] is valid memory; n > 0
// launch: grid-stride loop over n

__device__ bool check_bounds(float x) {
    return (x >= 0.0f && x < 1000.0f);
}

extern "C" __global__ void kernel_entry(float4* pos, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }

    float4& p = pos[i];
    if (!check_bounds(p.x)) {
        p.x = fminf(fmaxf(p.x, 0.0f), 999.0f);
    }
    if (!check_bounds(p.y)) {
        p.y = fminf(fmaxf(p.y, -500.0f), 500.0f);
    }
}
