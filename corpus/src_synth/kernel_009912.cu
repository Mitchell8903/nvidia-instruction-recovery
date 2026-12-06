// task: Filter out PSMs based on combined XCorr, delta Cn, and charge state (float, int)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* xcorr, float* deltacn, int* charges, int num_psms, int threshold_xcorr, float threshold_deltacn) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_psms) return;

    __shared__ float shared_xcorr[256];
    __shared__ float shared_deltacn[256];

    shared_xcorr[threadIdx.x] = xcorr[idx];
    shared_deltacn[threadIdx.x] = deltacn[idx];
    __syncthreads();

    if (shared_xcorr[threadIdx.x] > threshold_xcorr && shared_deltacn[threadIdx.x] < threshold_deltacn) {
        charges[idx + 1] = 0; // Out-of-bounds write
    }
}
