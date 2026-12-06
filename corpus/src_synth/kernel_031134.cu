// task: NMO (Normal Moveout) correction to a gather, double precision, linear interpolation
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input gather data, out: output gather data, dt: time sampling interval, dx: distance sampling interval, n: number of traces, m: number of samples per trace
// bounds: 0 <= i < n, 0 <= j < m
// launch: (n + 255) / 256, m

__device__ double linear_interpolate(double y1, double y2, double x1, double x2, double x) {
    return y1 + (y2 - y1) * (x - x1) / (x2 - x1);
}

extern "C" __global__ void kernel_entry(double* in, double* out, double dt, double dx, int n, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    for (int j = 0; j < m; ++j) {
        double t = (double)j * dt;
        double x = (double)i * dx;

        // Calculate interpolated value
        int idx1 = i - 1;
        int idx2 = i + 1;
        if (idx1 >= 0 && threadIdx.x % 2 == 0) {
            out[j] = linear_interpolate(in[i * m + j], in[idx1 * m + j], x, (double)(i - 1) * dx, x);
        } else if (idx2 < n && threadIdx.x % 2 != 0) {
            out[j] = linear_interpolate(in[i * m + j], in[idx2 * m + j], x, (double)(i + 1) * dx, x);
        } else {
            out[j] = in[i * m + j];
        }
    }
}
