// task: Simpson's 1/3 Rule for double error function (erf(x)) with per-block partial sums to global memory with vector loads
// injection_type: war_data_race

// args:   x0 (start point), xn (end point), N (number of intervals)
// bounds: x0 < xn, N is a multiple of blockDim.x
// launch: [x0] float, [xn] float, [N] int, [result] float*

extern "C" __global__ void kernel_entry(float x0, float xn, int N, float* result) {
    const int nthreads = blockDim.x;
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Block-specific bounds
    const long long start_idx = static_cast<long long>(bid * nthreads);
    const long long end_idx = start_idx + nthreads;

    // Block-specific partial sum
    float partial_sum = 0.0f;

    // Grid-stride loop for Simpson's rule
    for (long long i = start_idx; i < end_idx; i += nthreads) {
        if (i >= N) break;
        const float x = x0 + static_cast<float>(i) * ((xn - x0) / static_cast<float>(N));
        const float h = (xn - x0) / static_cast<float>(N);
        const float y = erf(x);
        partial_sum += (i % 2 == 1) ? 4.0f * y : (i % 4 == 0) ? 2.0f * y : y;
    }

    // Reduction to shared memory
    __shared__ float sdata[32];
    const int smem_size = sizeof(sdata) / sizeof(float);
    if (tid < smem_size) {
        sdata[tid] = partial_sum;
    }
    // Removed syncthreads here

    // Tree reduction within block
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory from thread 0 of each block
    if (tid == 0) {
        atomicAdd(result + bid, sdata[0]);
    }
}
