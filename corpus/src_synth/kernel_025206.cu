// task: General: Compute total sum of squares (TSS) for float data
// injection_type: oob_read

// args:   data - pointer to input data, n - number of elements
// bounds: n > 0
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* data, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    extern __shared__ float shared_data[];
    int shared_idx = threadIdx.x;
    shared_data[shared_idx] = data[idx] * data[idx]; // Original line
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (shared_idx < s) {
            shared_data[shared_idx] += shared_data[shared_idx + s]; // Original line
        }
        __syncthreads();
    }

    if (shared_idx == 0) {
        data[idx] = shared_data[0];
    }
}
