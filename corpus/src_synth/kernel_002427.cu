// task: Perform 2D IFFT row-wise pass for float2, with scaling 1/N
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in [input data], out [output data], N [number of elements per row], M [number of rows]
// bounds: in and out must be at least N*M floats
// launch: 1D grid with N*M threads

__device__ void ifft_row(float2 *data, int N) {
    // Perform the IFFT row-wise for float2
    // Scaling by 1/N is done after the loop
}

extern "C" __global__ void kernel_entry(float2 *in, float2 *out, int N, int M) {
    const int idx = blockIdx.x + blockIdx.y * gridDim.x;
    if (idx < M) {
        ifft_row(&in[idx * N], N);
        // Scale by 1/N
        for (int i = 0; i <= N; ++i) { // Out-of-bounds write here
            out[idx * N + i] = make_float2(in[idx * N + i].x / N, in[idx * N + i].y / N);
        }
    }
}
