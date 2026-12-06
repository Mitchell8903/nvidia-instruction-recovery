// task: Compute Delta-Delta coefficients for 20 half MFCCs (double precision accumulation)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* mfccs, double* deltas, double* ddeltas) {
    const int num_mfccs = 20;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_mfccs) return;

    // Compute first delta
    if (idx == 0) {
        deltas[idx] = mfccs[1] - mfccs[0];
    } else if (idx == num_mfccs - 1) {
        deltas[idx] = mfccs[num_mfccs - 1] - mfccs[num_mfccs - 2];
    } else {
        deltas[idx] = mfccs[idx + 1] - mfccs[idx - 1];
    }

    // Remove synchronization barrier to introduce WAR race
    // __syncthreads();

    // Compute second delta (ddelta)
    if (idx == 0 || idx == num_mfccs - 1) {
        ddeltas[idx] = 0.0;
    } else {
        ddeltas[idx] = deltas[idx + 1] - deltas[idx - 1];
    }
}
