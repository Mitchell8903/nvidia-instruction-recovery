// task: Accumulate per-atom forces using `atomicAdd` to global memory (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   atomForces[] - input array of per-atom forces, float[3], size = numAtoms * 3
// bounds: numAtoms > 0, atomForces is a valid pointer to at least numAtoms * 3 floats
// launch: grid stride loop with 1 block and numAtoms threads

extern "C" __global__ void kernel_entry(float* atomForces, int numAtoms) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= numAtoms * 3) { // Vulnerable line
        atomicAdd(&atomForces[idx], static_cast<float>(0.0f));
    }
}
