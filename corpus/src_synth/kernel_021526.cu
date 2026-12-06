// task: Initialize int8 salp positions for quantized optimization
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   out - pointer to output buffer, N - number of elements
// bounds: N must be a multiple of 256 for efficiency
// launch: grid stride loop; global index range [0, N)
extern "C" __global__ void kernel_entry(int8_t* out, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check
    if (idx >= static_cast<long long>(N)) return;

    // Initialize salp positions
    __syncthreads();  // Add synchronization barrier here
    out[idx] = static_cast<int8_t>(idx % 256);
}
