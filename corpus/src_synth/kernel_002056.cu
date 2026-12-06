// task: Perform 1D batched out-of-place double2 split-radix FFT
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in - input data, out - output data, N - number of elements per batch, B - batch size
// bounds: N is a power of two, B >= 1
// launch: <<<B/256, 256>>>(in, out, N, B)

extern "C" __global__ void kernel_entry(double2* in, double2* out, int N, int B) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * 256 + threadIdx.y;
    const long long linear_idx = static_cast<long long>(bid) * N + tid;

    if (linear_idx >= static_cast<long long>(B) * N) return;

    out[linear_idx] = in[linear_idx]; // Swap read and write
}
