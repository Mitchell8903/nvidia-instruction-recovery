// task: Update charges in a ReaxFF simulation (float, iterative).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_charges: float*, input/output charges
// bounds: N > 0, stride >= 1
// launch: N = global size, stride = block size

__device__ void update_charge(float& charge, const float& delta) {
    charge += delta;
}

extern "C" __global__ void kernel_entry(float* d_charges, const float* d_deltas, int N, int stride) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= N) {  // Vulnerability: out-of-bounds write
        update_charge(d_charges[idx], d_deltas[idx]);
    }
}
