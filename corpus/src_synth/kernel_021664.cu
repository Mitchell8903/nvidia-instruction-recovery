// task: Apply Blend Crossover (BLX-alpha) for double population.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   out: Output population array [double*]
//        pop1: First input population array [const double*]
//        pop2: Second input population array [const double*]
//        alpha: Blend parameter [double]
//        N: Size of each individual in the population [int]
// bounds: 0 <= out[i] < 2^63
//         0 <= pop1[i] < 2^63
//         0 <= pop2[i] < 2^63
//         0.0 <= alpha <= 1.0
// launch: Grid-stride loop over individuals, block size of N/32
extern "C" __global__ void kernel_entry(double* out, const double* pop1, const double* pop2, double alpha, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const long long offset = idx * 32;
    for (int i = 0; i < 32; ++i) {
        const long long base_idx = offset + i;
        out[base_idx + 1] = pop1[base_idx] * (1.0 - alpha) + pop2[base_idx] * alpha; // Out-of-bounds write
    }
}
