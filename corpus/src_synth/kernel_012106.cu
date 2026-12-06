// task: Check if an int element is a member of a sorted array of int ranges.
// injection_type: safe

// args:   arr_ranges - pointer to array of sorted ranges (start, end), arr_ranges_size - number of ranges, value - int to check
// bounds: arr_ranges is sorted by start in ascending order, each range is valid (start <= end)
// launch: block size must be 1

extern "C" __global__ void kernel_entry(const int* arr_ranges, int arr_ranges_size, int value) {
    if (blockDim.x != 1) return; // Ensure exactly one thread per block

    bool found = false;
    for (long long i = 0; i < arr_ranges_size && !found; ++i) {
        int start = arr_ranges[2 * i];
        int end = arr_ranges[2 * i + 1];
        if (start <= value && value <= end) {
            found = true;
        }
    }

    // Output the result in global memory or use shared memory for reduction
    extern __shared__ bool shared_result[];
    shared_result[threadIdx.x] = found;
    __syncthreads();

    // Reduce results to a single thread if needed
    if (threadIdx.x == 0) {
        bool local_found = false;
        for (int j = 0; j < blockDim.x; ++j) {
            local_found |= shared_result[j];
        }
        // Output the result or use it as needed
    }
}
