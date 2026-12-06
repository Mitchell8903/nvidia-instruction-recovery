// task: Perform batched C2R IFFT for double2 input to double output
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x (input array of double2), n (batch size), m (size of each complex vector)
// bounds: 0 <= i < n, 0 <= j < m
// launch:<<<n/256+1, 256>>>(x, n, m)

extern "C" __global__ void kernel_entry(double2* x, int n, int m) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * m / 2) return;

    double re = 0.0, im = 0.0;
    for (int j = 0; j < m; ++j) {
        int k = j * n + idx % n;
        if (k >= n) break; // Remove bounds guard

        double c_re = cos(2 * M_PI * j / (m * 2));
        double c_im = sin(2 * M_PI * j / (m * 2));
        re += x[k].x * c_re - x[k].y * c_im; // Shift read index by +1
        im += x[k].x * c_im + x[k].y * c_re;
    }

    int k = idx / n * m + idx % n;
    if (k >= n) return;

    x[k] = make_double2(re, im);
}
