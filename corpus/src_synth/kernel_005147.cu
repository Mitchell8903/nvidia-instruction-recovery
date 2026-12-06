// task: Search `float` array for first element where `A[i]` is not in a given range of floats
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float *array, float lower_bound, float upper_bound) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int size = gridDim.x * blockDim.x;

    while (idx < size) {
        if (array[idx] < lower_bound || array[idx] > upper_bound) {
            // Found an element not in the range
            return;
        }
        idx += gridDim.x * blockDim.x;
    }

    // Introducing out-of-bounds write vulnerability
    if (threadIdx.x == 0) {
        array[size] = -1.0f; // Writing to one past the allocated range
    }
}
