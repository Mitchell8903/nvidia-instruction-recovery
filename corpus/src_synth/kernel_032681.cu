// task: Receptor-ligand binding kinetics (double, system of ODEs)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   r0 [initial receptor concentration], l0 [initial ligand concentration], k_on [on rate constant], k_off [off rate constant]
// bounds: r0, l0, k_on, k_off are non-negative floats
// launch: grid size (1), block size (1)
extern "C" __global__ void kernel_entry(double* r, double* l, double r0, double l0, double k_on, double k_off) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx != 0) return; // Ensure only one thread runs

    double R = r0;
    double L = l0;

    for (int t = 0; t < 1000; ++t) {
        double dRdt = -k_on * R * L + k_off * R;
        double dLdt = -k_on * R * L + k_off * L;

        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        R += dRdt;
        L += dLdt;
    }

    r[0] = R;
    l[0] = L;
}
