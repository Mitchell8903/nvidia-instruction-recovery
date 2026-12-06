// task: Compute protein molecular weight from amino acid sequence (double, pre-computed AA masses)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   seq: pointer to input amino acid sequence, mass: pointer to input AA masses
// bounds: seq_len <= 1024, num_aas <= 50
// launch: grid-stride loop with block size (512, 1, 1)
extern "C" __global__ void kernel_entry(const char *seq, const double *mass, double *out, int seq_len, int num_aas) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len) return;

    double mol_weight = 0.0;
    for (int i = 0; i < num_aas; ++i) {
        if (seq[idx] == i + 'A') {
            mol_weight += mass[i];
            break;
        }
    }

    // Inject WAW data race by removing the atomic add
    out[idx] = mol_weight; // Non-atomic write instead of atomicAdd
}
