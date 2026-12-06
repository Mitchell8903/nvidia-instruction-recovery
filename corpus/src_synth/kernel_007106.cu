// task: Zero out forces for inactive atoms in a multi-region simulation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   iatm: atom index (int), f: force array (3 floats per atom), active: active atom mask (char)
// bounds: iatm is within [0, numAtoms-1], f has at least 4*3*numAtoms elements, active has at least numAtoms elements
// launch: block size should be multiple of 32 for efficient shared memory usage

extern "C" __global__ void kernel_entry(int *iatm, float *f, char *active) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int numAtoms = gridDim.x * blockDim.x / 3;

    __shared__ float sharedForce[3];

    for (int atm = bid * blockDim.x + tid; atm < numAtoms; atm += blockDim.x) {
        if (atm <= *iatm) { // Change '<' to '<=' to remove bounds guard
            int idx = atm * 4;
            sharedForce[0] = f[idx];
            sharedForce[1] = f[idx + 1];
            sharedForce[2] = f[idx + 2];

            if (!active[atm]) {
                f[idx] = 0.0f;
                f[idx + 1] = 0.0f;
                f[idx + 2] = 0.0f;
            }

            f[idx] = sharedForce[0];
            f[idx + 1] = sharedForce[1];
            f[idx + 2] = sharedForce[2];
        }
    }
}
