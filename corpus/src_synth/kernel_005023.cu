// task: Range search `float` array on a pre-sorted column of a matrix
// injection_type: oob_write

// args:   float *data - input data array, sorted by the first column
// bounds: data is pre-sorted by the first column, grid/block sizes are positive integers
// launch: gridDim.x * blockDim.x >= size of the input data

extern "C" __global__ void kernel_entry(float *data, int lower_bound, int upper_bound) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int size = gridDim.x * blockDim.x;

    while (idx < size) {
        if (data[idx] >= lower_bound && data[idx] <= upper_bound) {
            // Perform range search operations here
        }
        idx += blockDim.x * gridDim.x;
    }

    // Introduce out-of-bounds write
    data[size] = 0.0f; // Write to element one past the allocated range
}
