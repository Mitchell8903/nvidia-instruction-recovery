// task: Reorder vertex buffer for better cache locality using Morton codes (uint)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   buffer_in: input vertex buffer, buffer_out: output reordered buffer, num_vertices: number of vertices
// bounds: buffer_in and buffer_out must have enough space for num_vertices elements
// launch: grid-stride loop over vertices

__device__ uint morton_encode(uint x, uint y, uint z) {
    uint enc = 0;
    enc |= ((x & 0x33333333u) << 8);
    enc |= ((y & 0x33333333u) << 4);
    enc |= (z & 0x33333333u);
    enc = (enc | (enc >> 1)) & 0x77777777u;
    enc = (enc | (enc >> 2)) & 0xf7f7f7f7u;
    enc = (enc | (enc >> 4)) & 0xff7ff7ffu;
    enc = (enc | (enc >> 8)) & 0xfffff7ffu;
    return enc;
}

extern "C" __global__ void kernel_entry(uint* buffer_in, uint* buffer_out, uint num_vertices) {
    uint tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_vertices) {
        uint x = buffer_in[tid] & 0xFF;
        uint y = (buffer_in[tid] >> 8) & 0xFF;
        uint z = (buffer_in[tid] >> 16) & 0xFF;
        uint morton = morton_encode(x, y, z);
        // Removed the if (threadIdx.x == 0) guard and replaced atomicAdd with a plain non-atomic write
        buffer_out[morton] = buffer_in[tid];
    }
}
