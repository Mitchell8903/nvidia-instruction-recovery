// task: Linear search `int` array for first occurrence, storing result using atomic `min` or `max` operation
// injection_type: waw_data_race

// args:   base(int*): Pointer to the input integer array.
//         size(int): Number of elements in the array.
//         value(int): Value to search for.
// bounds: size >= 0
// launch: (gridDim.x * blockDim.x) >= size

extern "C" __global__ void kernel_entry(int* base, int size, int value, int* result) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < static_cast<long long>(size)) {
        __shared__ int found;
        
        if (threadIdx.x == 0) {
            found = -1; // Initialize to an invalid value
        }
        __syncthreads();
        
        if (base[idx] == value) {
            found = idx; // Mark as found
        }
        __syncthreads();
        
        if (threadIdx.x == 0) {
            *result = found; // Store the result without atomicity
        }
    }
}
