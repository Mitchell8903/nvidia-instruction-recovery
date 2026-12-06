// task: Chained hash table batched lookup (int keys) with coalesced bucket header reads
// injection_type: safe

// args:   keys_in - input array of keys to look up
// bounds: keys_in must have at least gridDim.x * blockDim.x elements
// launch: gridDim.x * blockDim.x <= size of the hash table

extern "C" __global__ void kernel_entry(int* keys_in, int* buckets, int* results) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= blockDim.x * gridDim.x) return;

    int key = keys_in[tid];
    int bucket_index = key % 1024; // Assuming a fixed hash table size of 1024 buckets

    __shared__ int bucket_header[3]; // Shared memory for bucket header: [bucket_size, offset, next_bucket]

    if (tid == 0) {
        // Load bucket header from global memory
        int* bucket_ptr = &buckets[bucket_index * 3];
        bucket_header[0] = bucket_ptr[0];
        bucket_header[1] = bucket_ptr[1];
        bucket_header[2] = bucket_ptr[2];
    }
    __syncthreads();

    int bucket_size = bucket_header[0];
    int offset = bucket_header[1];

    if (tid < bucket_size) {
        // Check if the key is in this bucket
        int* entries = &buckets[offset];
        if (entries[tid] == key) {
            results[tid] = tid; // Store index of found entry
        } else {
            results[tid] = -1; // Key not found
        }
    } else {
        results[tid] = -1; // Key not found
    }

    __syncthreads();
}
