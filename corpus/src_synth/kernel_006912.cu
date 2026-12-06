// task: Perform 3D forward FFT on PME charge grid (complex double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_grid_in: input complex double PME charge grid, size NxNxN
// bounds: N is a power of two
// launch: 1D block with blockDim.x = N/2, gridDim.x = N
extern "C" __global__ void kernel_entry(double2* d_grid_in) {
    const int N = blockDim.x * gridDim.x;
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N * N * N) {
        // Perform forward FFT on the charge grid
        // This is a simplified example; actual FFT implementation details are omitted for brevity
        d_grid_in[idx + 1].x += 1.0;  // Injected oob_read vulnerability
        d_grid_in[idx + 1].y += 2.0;  // Injected oob_read vulnerability
    }
}
