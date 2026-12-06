// task: Generate `float` uniform grid coordinates for domain decomposition.
// injection_type: safe

#include <cuda_runtime.h>

// args:   nPoints - number of points in the grid
// bounds: nPoints is positive
// launch: any
extern "C" __global__ void kernel_entry(int* out, int nPoints) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nPoints) {
        float x = static_cast<float>(idx) / (nPoints - 1);
        out[idx] = x;
    }
}
