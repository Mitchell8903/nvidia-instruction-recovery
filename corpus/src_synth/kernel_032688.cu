// task: Enzyme kinetics calculation (double, Michaelis-Menten, batched)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   S - substrate concentration array [N]
//         E - enzyme concentration array [N]
//         Ks - Michaelis constant [1]
//         Km - Michaelis constant [1]
//         Vmax - maximum reaction rate [1/s]
//         N - number of reactions [1]
// bounds: S, E arrays must be at least N elements
// launch: gridDim.x * blockDim.x >= N

__device__ double mm(double S, double E, double Ks, double Km, double Vmax) {
    return Vmax * (S * E) / ((Ks + S) * (Km + E));
}

extern "C" __global__ void kernel_entry(const double* S, const double* E, double* C, double Ks, double Km, double Vmax, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Introduce WAR data race by removing the synchronization barrier
    C[idx] = mm(S[idx], E[idx], Ks, Km, Vmax);
}
