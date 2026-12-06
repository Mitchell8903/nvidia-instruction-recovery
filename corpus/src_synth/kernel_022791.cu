// task: Initialize particle positions (double) from a file-backed unified memory region.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* particles, const char* file_data, long long num_particles) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    // Assuming file_data is in a format where each particle position is stored as 3 consecutive doubles
    const long long data_offset = idx * 3;
    particles[idx] = *(reinterpret_cast<const double*>(file_data + data_offset));
}
