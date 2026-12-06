// task: Cross-fade between two `double` audio streams using sine interpolation
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a1 - pointer to first audio stream
//        a2 - pointer to second audio stream
//        out - output audio stream
//        len - length of the audio streams
// bounds: a1, a2, and out are valid pointers
// launch: grid-stride loop over indices 0 to len-1

extern "C" __global__ void kernel_entry(const double* a1, const double* a2, double* out, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    double f = static_cast<double>(threadIdx.x) / blockDim.x; // interpolation factor
    __syncthreads();

    double v1 = a1[idx]; // out-of-bounds read here
    double v2 = a2[idx];
    __syncthreads();

    out[idx] = v1 * sin(2.0 * M_PI * f) + v2 * cos(2.0 * M_PI * f);
}
