// task: Ligand-protein scoring function evaluation (float, grid interpolation, per-ligand)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   ligands: float* to array of ligand scores, protein: float* to protein score, output: float* to store ligand-protein scores, grid_size: int grid size
// bounds: ligands has at least grid_size elements, protein has 1 element, output has at least grid_size elements
// launch: gridDim.x * blockDim.x == grid_size

__device__ float interpolate(float x, float x0, float y0, float x1, float y1) {
    return y0 + (x - x0) * (y1 - y0) / (x1 - x0);
}

extern "C" __global__ void kernel_entry(float* ligands, float* protein, float* output, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= grid_size) {  // Change < to <= to introduce out-of-bounds read
        output[idx] = interpolate(ligands[idx], 0.0f, -1.0f, 1.0f, 1.0f);
    }
}
