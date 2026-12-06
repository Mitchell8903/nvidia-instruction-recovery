// task: Fill a buffer (double) with a constant value representing discount factor.
// injection_type: raw_data_race

// args:   dst: output buffer, value: double to fill the buffer with, count: number of elements in the buffer
// bounds: dst is a valid pointer, count > 0
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(double* dst, const double value, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(count)) return;

    dst[idx] = value;  // Removed __syncthreads()
}
