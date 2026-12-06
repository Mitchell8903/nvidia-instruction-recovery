// task: L1 norm calculation for float vector (sum(abs(A[i])))
// injection_type: raw_data_race

// args:   A - input float array; n - size of the array
// bounds: A must be a valid pointer to at least n elements; n >= 1
// launch: One block with enough threads for all elements

extern "C" __global__ void kernel_entry(float* A, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        extern __shared__ float sdata[];
        sdata[threadIdx.x] = abs(A[idx]);
        // Removed syncthreads here to introduce the race
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s)
                sdata[threadIdx.x] += sdata[threadIdx.x + s];
            __syncthreads();
        }
        if (threadIdx.x == 0)
            A[blockIdx.x] = sdata[0];
    }
}
