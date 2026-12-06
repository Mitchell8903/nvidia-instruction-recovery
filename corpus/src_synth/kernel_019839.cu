// task: Update particle charges based on charge equilibration model (float).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void update_charge(float* charges, int idx, int N) {
    float sum = 0.0f;
    for (int i = -1; i <= 2; ++i) { // Change to 2 to include out-of-bounds access
        int neighbor = idx + i;
        if (neighbor >= 0 && neighbor < N) {
            sum += charges[neighbor];
        }
    }
    charges[idx] *= sum / 3.0f;
}

extern "C" __global__ void kernel_entry(float* charges, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    update_charge(charges, idx, N);
}
