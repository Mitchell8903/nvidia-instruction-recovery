// task: BEM 2D boundary element influence matrix assembly (complex float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   r1: float* - output matrix
//        x1: float* - input points x coordinates
//        y1: float* - input points y coordinates
//        x2: float* - input points x coordinates
//        y2: float* - input points y coordinates
//        n1: int    - number of elements in r1 array
//        n2: int    - number of elements in r2 arrays
// bounds: 0 <= i < n1, 0 <= j < n2
// launch: (n1 + blockDim.x - 1) / blockDim.x blocks, grid stride loop

extern "C" __global__ void kernel_entry(float* r1, float* x1, float* y1, float* x2, float* y2, int n1, int n2) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n1) return;

    for (int j = 0; j < n2; ++j) {
        long long i = static_cast<long long>(idx);
        float dx = x1[i] - x2[j];
        float dy = y1[i] - y2[j];
        r1[i * n2 + j] = dx * dx + dy * dy;
    }
}
