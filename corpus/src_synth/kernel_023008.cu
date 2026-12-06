// task: Initialize particle positions (double) using `__ldg` from a large constant buffer.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos_buffer: double pointer to constant buffer, n: number of particles
// bounds: pos_buffer is large enough for n doubles, n > 0
// launch: grid-stride loop with n threads

extern "C" __global__ void kernel_entry(const double *pos_buffer, double *out, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        out[idx] = __ldg(&pos_buffer[idx]);  // Removed __syncthreads()
    }
}
