// task: Apply 1/N scaling and complex conjugate to 1D double2 IFFT output
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in[0]: input array of double2, out[0]: output array of double2, N: size of the IFFT
// bounds: 0 <= i < N
// launch: threads per block = min(N, 1024), blocks per grid = (N + 1023) / 1024

extern "C" __global__ void kernel_entry(double2* in, double2* out, int N) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i <= N) { // <-- changed '<' to '<=' to introduce an out-of-bounds read
        // Apply 1/N scaling
        double scale = 1.0 / static_cast<double>(N);
        double2 scaled_val = make_double2(in[i].x * scale, in[i].y * scale);

        // Apply complex conjugate
        out[i] = make_double2(scaled_val.x, -scaled_val.y);
    }
}
