// task: Compute pseudo-component properties (double, for simplified compositional models)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   props_in: input properties array of size nComp * nCells
// bounds: props_in is not null, nComp and nCells are positive integers
// launch: gridDim.x == (nComp + 255) / 256, blockDim.x == 256
extern "C" __global__ void kernel_entry(double* props_out, const double* props_in, int nComp, int nCells) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(nComp * nCells)) return;

    const int cellIdx = static_cast<int>(idx / nComp);
    const int compIdx = idx % nComp;

    double propertySum = 0.0;
    for (int i = 0; i <= nComp; ++i) { // Out-of-bounds write here
        if (compIdx == i) continue;
        propertySum += props_in[i * nCells + cellIdx];
    }

    props_out[idx] = propertySum / static_cast<double>(nComp - 1);
}
