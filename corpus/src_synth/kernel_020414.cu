// task: Unpack contracted Gaussian coefficients from global memory to shared memory for ERI.
// injection_type: waw_data_race

// args:   d_in: input coefficients, d_out: output shared memory, nCoeffs: number of coefficients to unpack, blockSize: block size
// bounds: nCoeffs is a multiple of blockDim.x and within bounds for global and shared memory access
// launch: gridDim.x * blockDim.x >= nCoeffs

extern "C" __global__ void kernel_entry(const float* d_in, float* d_out, int nCoeffs) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Bounds check for global memory access
    if (tid + bid * blockDim.x < nCoeffs) {
        // Unpack and write to shared memory without atomicity
        d_out[0] = d_in[tid + bid * blockDim.x];
    }

    __syncthreads();
}
