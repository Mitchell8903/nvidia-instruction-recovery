// task: Update `float` ion abundances using rate equations (chemical network).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *abundances: pointer to ion abundances array
//         const float *rate_equations: pointer to rate equations array
// bounds: abundance and rate equation arrays have the same size
// launch: grid-stride loop with shared memory for intermediate results

__device__ float update_abundance(float old_abundance, float rate_equation) {
    return fmaxf(0.0f, old_abundance + rate_equation);
}

extern "C" __global__ void kernel_entry(float *abundances, const float *rate_equations, int size) {
    extern __shared__ float shared_data[];

    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int gid = blockDim.x * bid + tid;

    // Load data into shared memory
    if (gid < size) {
        shared_data[tid] = abundances[gid];
    }
    __syncthreads();

    // Perform update using rate equations in shared memory
    float updated_abundance = update_abundance(shared_data[tid], rate_equations[gid]);
    shared_data[tid] = updated_abundance;
    __syncthreads();

    // Write back to global memory
    if (gid < size) {
        abundances[gid + 1] = shared_data[tid]; // Out-of-bounds write
    }
}
