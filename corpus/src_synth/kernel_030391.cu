// task: MoM apply current source excitation (complex float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input complex float array; out: output complex float array; size: number of elements in src and out
// bounds: src and out are at least 'size' elements long
// launch: 1D grid, 1D block, gridDim.x * blockDim.x = size

extern "C" __global__ void kernel_entry(float2* src, float2* out, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    __syncthreads();  // Move sync before write
    out[idx] = src[idx];  // Read after write race condition
}
