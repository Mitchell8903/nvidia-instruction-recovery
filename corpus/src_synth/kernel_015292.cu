// task: Calculate `double` specific enthalpy from internal energy and pressure.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   e - double, internal energy per unit mass (input)
//        p - double, pressure per unit mass (input)
//        h - double*, specific enthalpy per unit mass (output)
// bounds: e >= 0, p > 0
// launch: grid-stride loop with block size 128

extern "C" __global__ void kernel_entry(double* e, double* p, double* h, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Calculate specific enthalpy using the formula: h = u + p
        __syncthreads(); // Remove this barrier to introduce a WAR data race
        h[idx] = e[idx] + p[idx];
    }
}
