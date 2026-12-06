// task: Digitize hits in a silicon strip detector (int)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int digitize_hit(int hit) {
    return hit > 100 ? 255 : (hit < -100 ? 0 : hit + 128);
}

extern "C" __global__ void kernel_entry(const int* hits_in, int* hits_out, int n_hits) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n_hits) {  // Introduce out-of-bounds write by changing < to <=
        hits_out[idx] = digitize_hit(hits_in[idx]);
    }
}
