// task: Map grid values back to AO basis for DFT Fock matrix construction, double precision.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   val: input value, idx: global index, map: lookup table, size: size of lookup table
// bounds: 0 <= idx < size
// launch: grid-stride loop over all values in global memory
__device__ double apply_map(double val, int idx, const double* map, int size) {
    if (idx >= size) return val;
    return map[idx];
}

extern "C" __global__ void kernel_entry(double* out, const double* in, const double* map, int size) {
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    double result = apply_map(in[global_idx], global_idx, map, size);
    // Remove the synchronization barrier
    out[global_idx] = result;  // Race condition here
}
