// task: Range search `int` array within a thread block using shared memory
// injection_type: oob_write

// args:   values: input int array, n: number of elements in array, target: search value, results: output bool array indicating if each element is within range
// bounds: values pointer not null, n > 0, results pointer not null
// launch: grid size 1, block size >= n

extern "C" __global__ void kernel_entry(int* values, int n, int target, char* results) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= n) { // Introduce out-of-bounds write by weakening the bounds check
        // Initialize shared memory
        extern __shared__ int shared_values[];
        
        // Load data into shared memory
        shared_values[threadIdx.x] = values[idx];
        __syncthreads();
        
        // Perform range search
        results[idx] = shared_values[threadIdx.x] == target ? 1 : 0;
    }
}
