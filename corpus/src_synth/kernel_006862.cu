// task: Compute virial temperature for the system (float, statistical mechanics).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   T (output virial temperature), virials (input virial values per atom), nAtoms (number of atoms)
// bounds: nAtoms > 0
// launch: grid stride loop over atoms, one thread per atom

extern "C" __global__ void kernel_entry(float* T, const float* virials, int nAtoms) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nAtoms) return;

    // Inject out-of-bounds read
    float virial = virials[i + 1]; // Shift index by +1

    atomicAdd(T, virial);
}
