// task: Apply Cys carbamidomethylation mass shift to theoretical fragment ions (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   masses: array of fragment ion masses (float), nMasses: number of fragment ions (int)
// bounds: masses is a valid pointer, nMasses > 0
// launch: grid size * block size >= nMasses

extern "C" __global__ void kernel_entry(float* masses, int nMasses) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nMasses) {
        // Cys carbamidomethylation mass shift is typically 57.021463
        masses[idx] += 57.021463f;
    }
}
