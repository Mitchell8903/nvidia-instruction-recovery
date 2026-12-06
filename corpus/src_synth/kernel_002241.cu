// task: Compute 3D C2R float IFFT via slice-row-column with planar input
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in (float*): Input 3D IFFT data, planar layout
// bounds: in is a 3D array of size NxNxN
// launch: gridDim = (N/256, N/256, N), blockDim = (256, 256, 1)
extern "C" __global__ void kernel_entry(float* in) {
    const int N = blockDim.x * gridDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= N || idy >= N) return;

    for (int iz = 0; iz < N; ++iz) {
        // Access input in planar format
        float val = in[idx + idy * N + iz * N * N];
        // Perform IFFT slice-row-column operation here
        // Example: val = some_complex_fft_operation(val);
        // For demonstration, just assign it back to the same location
        if (idx % 2 == 0) __syncthreads();
        in[idx + idy * N + iz * N * N] = val;
    }
}
