// task: Compute protein abundance using a normalized spectral count (int, division)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   spectrum_count: [input int array] - count of spectra for each peptide
// bounds: N <= 1024, stride >= 32
// launch: 1 block per grid with blockDim.x = min(N, 512), and gridDim.x calculated to cover N

__device__ float safe_divide(int a, int b) {
    return (b == 0) ? 0.0f : static_cast<float>(a) / b;
}

extern "C" __global__ void kernel_entry(const int* spectrum_count, int n, float* abundance, int stride) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= static_cast<long long>(n)) return;

    int count = 0;
    for (int i = idx; i < n; i += gridDim.x * blockDim.x) {
        count += spectrum_count[i];
    }

    __syncthreads(); // divergent_thread: moved inside an if block

    if (threadIdx.x % 2 == 0) { // condition depends on threadIdx.x
        abundance[idx] = safe_divide(count, stride);
    }
}
