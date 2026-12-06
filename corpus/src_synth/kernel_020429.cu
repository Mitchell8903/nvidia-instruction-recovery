// task: Check SCF convergence criteria (RMS difference of P matrix elements), double.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const double* p_old, const double* p_new, double* rms_diff, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    double diff = p_old[idx] - p_new[idx]; // Injected oob_read here
    double local_rms = diff * diff;

    __shared__ double shared_rms[256];
    shared_rms[threadIdx.x] = local_rms;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_rms[threadIdx.x] += shared_rms[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        rms_diff[blockIdx.x] = shared_rms[0];
    }
}
