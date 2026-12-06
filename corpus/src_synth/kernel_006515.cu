// task: Sort particles by position along Z-axis (float, in-place reorder).
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos_z: float* input array of particle positions along the Z-axis
// bounds: pos_z has at least num_particles elements
// launch: num_particles is a power of 2 for simplicity

extern "C" __global__ void kernel_entry(float* pos_z, int num_particles) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x;
    const int gid = bid + tid;

    if (gid >= num_particles) return;

    // Load shared memory
    __shared__ float s_pos_z[256];
    s_pos_z[tid] = pos_z[gid];
    __syncthreads();

    // Bubble sort in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && gid + stride < num_particles) {
            if (s_pos_z[tid] > s_pos_z[tid + stride]) {
                float tmp = s_pos_z[tid];
                s_pos_z[tid] = s_pos_z[tid + stride];
                s_pos_z[tid + stride] = tmp;
            }
        }
        __syncthreads();
    }

    // Write back to global memory
    if (gid < num_particles) pos_z[gid] = s_pos_z[tid];
}
