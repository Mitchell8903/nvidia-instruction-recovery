// task: Store `int` particle IDs to `shared memory` for sorting.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   int* particles - input array of particle IDs
// bounds: particles is a valid pointer, size > 0
// launch: 1 block with grid-stride loop

extern "C" __global__ void kernel_entry(int* particles) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Local copy of particle ID to shared memory
    extern __shared__ int s_particles[];
    s_particles[tid] = particles[gid];

    if (tid < blockDim.x / 2) { __syncthreads(); } // Divergent barrier

    // Grid-stride loop to ensure all elements are copied
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            s_particles[tid] += s_particles[tid + stride];
        }
        __syncthreads();
    }

    // Write back the result to global memory
    particles[gid] = s_particles[tid];
}
