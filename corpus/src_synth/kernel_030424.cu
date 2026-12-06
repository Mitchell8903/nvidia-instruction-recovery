// task: PIC charge deposition to grid (linear interpolation, float, atomics)
// injection_type: safe

#include <cuda_runtime.h>

// args:   xqy[3]: position of charge in 3D space (float)
// bounds: xqy within [0, dim-1] for each dimension
// launch: grid-stride loop over the dimensions; block size must be 1

extern "C" __global__ void kernel_entry(float* charges, float* grid, const float* xqy, long long dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3) return;

    float px = xqy[idx];
    int ix = static_cast<int>(px);
    float fx = px - ix;

    if (ix < 0 || ix > dim - 2) return; // Bounds check

    long long offset = idx * dim * dim;
    for (long long j = 0; j < dim; ++j) {
        for (long long k = 0; k < dim; ++k) {
            float w1 = (1 - fx) * grid[offset + j * dim + k];
            float w2 = fx * grid[offset + (j + 1) * dim + k];
            atomicAdd(&charges[j * dim + k], w1 + w2);
        }
    }
}
