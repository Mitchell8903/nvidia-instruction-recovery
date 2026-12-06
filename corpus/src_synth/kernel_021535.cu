// task: Apply boundary checks to float slime mould positions
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_pos: input/output array of float positions, n: number of positions, bounds: boundary dimensions (min and max)
// bounds: n > 0, bounds are valid floats
// launch: grid-stride loop over all positions

extern "C" __global__ void kernel_entry(float* d_pos, int n, const float2* bounds) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = d_pos[idx * 3];
        float y = d_pos[idx * 3 + 1];
        float z = d_pos[idx * 3 + 2];

        x = max(bounds->x, min(x, bounds->y));
        y = max(bounds->x, min(y, bounds->y));
        z = max(bounds->x, min(z, bounds->y));

        d_pos[idx * 3] = x;
        d_pos[idx * 3 + 1] = y;
        d_pos[idx * 3 + 2] = z;
    }
}
