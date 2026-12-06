// task: Calculate internal energy changes due to pressure work (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p_in: input pressures (float*), dV_in: differential volumes (float*), n_in: number of elements (int)
// bounds: p_in and dV_in are valid at indices [0, n_in-1]
// launch: 1D block; grid size determines n_in

__device__ float calculate_work(float pressure, float volume) {
    return -pressure * volume;
}

extern "C" __global__ void kernel_entry(float* p_in, float* dV_in, float* result_out, int n_in) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n_in) {  // Out-of-bounds write here
        float work = calculate_work(p_in[idx], dV_in[idx]);
        atomicAdd(result_out, work);
    }
}
