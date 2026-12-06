// task: Calculate the fidelity susceptibility (double, quantum metric tensor components)
// injection_type: safe

#include <cuda_runtime.h>

// args:   double *result - output array to store results
// bounds: result is large enough to hold all computed values
// launch: grid-stride loop with uniform block size

__device__ double calculate_component(int i, int j) {
    // Example calculation for simplicity
    return static_cast<double>(i * j);
}

extern "C" __global__ void kernel_entry(double *result, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * N) {
        int i = idx / N;
        int j = idx % N;
        result[idx] = calculate_component(i, j);
    }
}
