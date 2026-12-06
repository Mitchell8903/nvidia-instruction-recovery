// task: Reorder particles based on Z-order curve (float3, in-place).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ int z_order(float x, float y, float z) {
    unsigned int ix = __float_as_uint(x);
    unsigned int iy = __float_as_uint(y);
    unsigned int iz = __float_as_uint(z);

    ix = (ix | (ix << 8)) & 0x03FF03FF;
    ix = (ix ^ (ix >> 4)) & 0x03F03F03;
    ix = (ix ^ (ix >> 2)) & 0x01F01F01;

    iy = (iy | (iy << 8)) & 0x03FF03FF;
    iy = (iy ^ (iy >> 4)) & 0x03F03F03;
    iy = (iy ^ (iy >> 2)) & 0x01F01F01;

    iz = (iz | (iz << 8)) & 0x03FF03FF;
    iz = (iz ^ (iz >> 4)) & 0x03F03F03;
    iz = (iz ^ (iz >> 2)) & 0x01F01F01;

    return ((ix << 16) | (iy << 8) | iz);
}

extern "C" __global__ void kernel_entry(float3 *positions, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float3 pos = positions[idx];
    int z_o = z_order(pos.x, pos.y, pos.z);

    __shared__ float3 shared_pos[256];
    int shared_idx = threadIdx.x % 256;
    shared_pos[shared_idx] = pos;

    // Removed __syncthreads() here
    for (int stride = 1; stride < blockDim.x / 2; stride *= 2) {
        if (threadIdx.x >= stride && shared_idx - stride >= 0) {
            int other_z_o = z_order(shared_pos[shared_idx - stride].x, shared_pos[shared_idx - stride].y, shared_pos[shared_idx - stride].z);
            if (other_z_o > z_o) {
                float3 tmp = shared_pos[shared_idx];
                shared_pos[shared_idx] = shared_pos[shared_idx - stride];
                shared_pos[shared_idx - stride] = tmp;
                z_o = other_z_o;
            }
        }
    }

    __syncthreads(); // Moved __syncthreads() here

    if (threadIdx.x < num_particles) {
        positions[idx] = shared_pos[threadIdx.x % 256];
    }
}
