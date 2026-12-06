// task: Update particle charge values based on a reaction scheme (float)
// injection_type: oob_write

// args:   p_charge: output array of particle charges, float*
// bounds: N is number of particles, 0 <= i < N
// launch: grid-stride loop, N threads per block, single block

#include <cuda_runtime.h>

__device__ void update_charge(float& charge) {
    // Example reaction scheme: negate the charge
    charge = -charge;
}

extern "C" __global__ void kernel_entry(float* p_charge, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i <= N) {  // Injected oob_write vulnerability
        update_charge(p_charge[i]);
    }
}
