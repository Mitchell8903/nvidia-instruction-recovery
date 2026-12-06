// task: Calculate `float` atmospheric boundary layer turbulent kinetic energy.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u: input velocity field (float), v: input velocity field (float), w: input velocity field (float), n: size of the grid (int)
// bounds: n > 0, grid stride loop used for bounds safety
// launch: threads per block must be a power of two, grid dimensions must be multiples of block dimensions
extern "C" __global__ void kernel_entry(float* u, float* v, float* w, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n*n*n) return;

    __shared__ float s_u[32], s_v[32], s_w[32];
    s_u[threadIdx.x] = u[idx];
    s_v[threadIdx.x] = v[idx];
    s_w[threadIdx.x] = w[idx];

    __syncthreads();

    if (idx < n*n*n) {
        float ku = s_u[(threadIdx.x + 1) % blockDim.x];
        float kv = s_v[(threadIdx.x + 2) % blockDim.x];
        float kw = s_w[(threadIdx.x + 4) % blockDim.x];
        float tu = ku - s_u[threadIdx.x];
        float tv = kv - s_v[threadIdx.x];
        float tw = kw - s_w[threadIdx.x];
        float tk = tu * tu + tv * tv + tw * tw;
        u[idx] = tk;  // Out-of-bounds write here
    }
}
