// task: Compute two-electron integral screening with Schwarz bound (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   i, j, k, l, n - indices of four electrons and size of integral array
// bounds: 0 <= i, j, k, l < n, n > 0
// launch: 1D block with at least (n * (n + 1) / 2) threads

extern "C" __global__ void kernel_entry(char* out, const float* integrals, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)n * (n + 1) / 2) return;

    int i = (int)(sqrtf(8.0 * idx + 1.0) - 1.0) / 2;
    int j = (int)((2 * i + 3 - sqrtf((4 * i + 6) * (4 * i + 8))) / 2);
    int k = idx - ((i * (i + 1)) / 2) - ((j * (j + 1)) / 2);
    int l = n - 1;

    if (k >= j) return;

    // Remove the synchronization barrier
    float integral = integrals[i * n + j];
    float screening = integral * integral / (float)(n * (n - 1));

    out[idx] = static_cast<char>(screening);  // WAR vulnerability here
}
