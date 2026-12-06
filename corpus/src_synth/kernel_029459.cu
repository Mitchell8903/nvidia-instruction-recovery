// task: Rebuild vertex buffer after decimation (out-of-place, float3)
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos_in: input positions, pos_out: output positions, idx_map: index map, n_in: number of input vertices, n_out: number of output vertices
// bounds: pos_in and pos_out must be large enough to hold n_in and n_out vertices respectively. idx_map is an array of size n_out containing valid indices into pos_in.
// launch: gridDim.x * blockDim.x >= n_out

extern "C" __global__ void kernel_entry(float3* pos_in, float3* pos_out, int* idx_map, int n_in, int n_out) {
    const int out_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (out_idx < n_out) {
        const int in_idx = idx_map[out_idx];
        if (in_idx >= 0 && in_idx < n_in) {
            pos_out[out_idx] = pos_in[in_idx];
        }
    }
}
