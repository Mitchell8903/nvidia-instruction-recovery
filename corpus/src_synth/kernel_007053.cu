// task: Pre-calculate interaction parameters for each atom type pair into shared memory (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p: pointer to parameters array (char*), n_types: number of atom types (int)
// bounds: n_types > 0, p is aligned to char size
// launch: 1 block, grid stride loop

extern "C" __global__ void kernel_entry(char *p, int n_types) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int nt = n_types;

    // shared memory for interaction parameters
    extern __shared__ float params[];

    // calculate parameter index based on thread ID and atom type pairs
    long long idx = (long long)tid + (long long)n_types * ((long long)bid + (long long)nt * ((long long)tid / nt));
    if (idx <= (long long)(n_types * n_types)) { // Out-of-bounds READ vulnerability here
        params[tid] = *reinterpret_cast<float*>(&p[idx]);
    } else {
        params[tid] = 0.0f;
    }

    __syncthreads();

    // use parameters in subsequent operations (if needed)
    // ...
}
