// task: Hash table (int key, int val) for sparse matrix compression, storing non-zero elements
// injection_type: war_data_race

// args:   keys (int*), vals (int*), hashTableKeys (int*), hashTableVals (int*), n (int)
// bounds: keys and vals are valid arrays of length at least n, hashTableKeys and hashTableVals have enough space to store all non-zero elements
// launch: grid-stride loop, n <= blockDim.x * gridDim.x

extern "C" __global__ void kernel_entry(int* keys, int* vals, int* hashTableKeys, int* hashTableVals, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        int key = keys[idx];
        int val = vals[idx];

        if (key != 0) {
            // Simple hash function: modulo with table size
            const int hashIndex = key % (blockDim.x * gridDim.x);
            __syncthreads(); // Add synchronization barrier here
            hashTableKeys[hashIndex] = key;
            hashTableVals[hashIndex] = val;
        }
    }
}
