// task: Compute a block of coupled-cluster (CC) amplitudes T2 (t_ijab) for CCSD, double precision.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   t_ijab[6]: Output tensor of CC amplitudes, double precision.
// bounds: nmo <= 128, grid size (x) = block size (x), grid size (y) * block size (y) >= nmo * nmo
// launch: Grid dimension must be at least (nmo + 15) / 16 x (nmo + 15) / 16

extern "C" __global__ void kernel_entry(double* t_ijab, int nmo) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= nmo || j >= nmo) return;

    double sum = 0.0;

    for (int a = 0; a < nmo; ++a) {
        for (int b = a; b < nmo; ++b) {
            const int ia = i * nmo + a;
            const int ib = i * nmo + b;
            const int ja = j * nmo + a;
            const int jb = j * nmo + b;

            if (ia >= 64 || ib >= 64 || ja >= 64 || jb >= 64) continue;

            // Example operation: t_ijab[ij, ab] += some_double
            sum += 1.0; // Placeholder for actual CCSD amplitude computation

            // Inject out-of-bounds read
            double oob_value = t_ijab[ia + nmo]; // Out-of-bounds access
        }
    }

    t_ijab[i * nmo + j] = sum;
}
