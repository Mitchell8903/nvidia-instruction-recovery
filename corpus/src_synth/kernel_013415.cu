// task: Update particle attributes based on interaction with a vector field (float3, float3)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p: particles to update, v: vector field, dt: time step
// bounds: p is 2D array of [x, y] positions, v is 2D array of [vx, vy] vectors, both have same shape
// launch: grid-stride loop over particles

extern "C" __global__ void kernel_entry(float *p, const float *v, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 2 * gridDim.x * blockDim.x) {
        long long x = static_cast<long long>(idx / 2);
        long long y = idx % 2;

        float px = p[2 * x];
        float py = p[2 * x + 1];

        float vx = v[2 * x]; // oob read here
        float vy = v[2 * y];

        px += vx * dt;
        py += vy * dt;

        p[2 * x] = px;
        p[2 * x + 1] = py;
    }
}
