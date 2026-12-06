// task: Double hashing insert (unsigned int key, unsigned int val) using two distinct hash functions
// injection_type: waw_data_race

// args:   key (unsigned int), value (unsigned int)
// bounds: None
// launch: grid-stride loop, no shared memory

extern "C" __global__ void kernel_entry(unsigned int* keys, unsigned int* values, bool* exists, unsigned int N) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    unsigned int key = keys[idx];
    unsigned int value = values[idx];

    // Hash functions
    unsigned int hash1 = key % 0x7FFFFFFF;
    unsigned int hash2 = (key * 31) % 0x7FFFFFFF;

    for (int i = 0; i < N; ++i) {
        unsigned int idx1 = (hash1 + i * hash2) % N;
        unsigned int idx2 = (hash2 + i * hash1) % N;

        if (keys[idx1] == key) {
            exists[idx1] = true;
            return;
        }

        if (keys[idx2] == key) {
            exists[idx2] = true;
            return;
        }
    }

    // If not found, do nothing
}
