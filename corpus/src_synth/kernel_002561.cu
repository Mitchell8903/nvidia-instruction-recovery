// task: Generate 2D IFFT double2 twiddle factors for column passes
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double2* twiddles, long long N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * N / 4) return;

    double2 t;
    t.x = cos(2.0 * M_PI * idx / N);
    t.y = -sin(2.0 * M_PI * idx / N);

    twiddles[idx] = t; // Removed __syncthreads()
}
