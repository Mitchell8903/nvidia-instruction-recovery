// task: Graph analysis: radius approximation (int radius_approx)
// injection_type: raw_data_race

// args:   A: input array, n: number of elements, r: radius value
// bounds: A must be a valid pointer to an array of at least n elements; 0 <= r < n
// launch: Grid and block sizes should be such that gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(int* A, int n, int r) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int sum = 0;
    for (int i = -r; i <= r; ++i) {
        int neighbor_idx = idx + i;
        if (neighbor_idx >= 0 && neighbor_idx < n) {
            sum += A[neighbor_idx];
        }
    }

    __shared__ int shared_sum;
    shared_sum = sum;

    // Removed the syncthreads here to introduce a race condition
    // __syncthreads();

    A[idx] = shared_sum; // Race condition: read before write by other threads
}
