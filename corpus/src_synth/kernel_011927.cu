// task: Hash table (int key, int val) with a fixed-size table for testing worst-case collision scenarios
// injection_type: divergent_thread

// args:   base - base address of the hash table (int*), size - size of the hash table (int), key - key to insert (int), val - value to associate with the key (int)
// bounds: 0 <= key < 2^31, 0 <= size <= 2^31
// launch: grid-stride loop; no special launch contract

extern "C" __global__ void kernel_entry(int* base, int size, int key, int val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // hash function: simple modulo
    int slot = key % size;
    
    // linear probing to find an empty slot or the key itself
    while (base[slot] != 0 && base[slot] != -key) {
        slot = (slot + 1) % size;
    }

    // insert the key and value
    if (base[slot] == 0) {
        if (threadIdx.x < 32) { __syncthreads(); } // Introduce barrier divergence
        base[slot] = key;
        base[size + slot] = val;
    }
}
